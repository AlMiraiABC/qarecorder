# 客户端接入指南

给前端与移动端开发者看的落地说明。[openapi.yaml](openapi.yaml) 由 FastAPI 路由和模型自动生成，不手工维护，也不再提供预生成的 TypeScript 类型。

在仓库根目录执行 `uv run --frozen --extra dev --directory apps/server python export_openapi.py` 更新文档，无需启动数据库或模型。运行中的服务提供 `/openapi.json`、Swagger UI（`/docs`）和 ReDoc（`/redoc`）。生成文档仅覆盖代码已声明的信息；未明确声明的错误响应、流式或二进制内容等细节仍需参考本指南与服务端实现。

**这份文档只讲契约里看不出来的东西**：调用顺序、单位、容易踩的坑。

## 鉴权

所有请求带 `Authorization: Bearer <token>`。当前是固定 token（`dev-token`），
替换点只有服务端 `api/deps.py` 的 `require_user`，客户端不需要改。

## 错误格式

失败一律返回 `application/problem+json`（RFC 7807）：

```json
{"type": "about:blank", "title": "拒绝执行", "status": 400, "detail": "至少指定 from / to / audioSourceIds 之一"}
```

不要按 `{"detail": ...}` 解析——那是 FastAPI 默认格式，本项目统一拦掉了。

## 时间单位

| 概念 | 单位 | 字段 |
| --- | --- | --- |
| 音频内偏移 | **毫秒** | `audioStartOffset` / `audioEndOffset` / `offsetMs` |
| 绝对时刻 | ISO 8601 UTC | `absoluteStartDateTime` / `absoluteDateTime` |
| 时间区间参数 | 半开 `[from, to)` | `from` / `to` |

偏移用毫秒而不是字节或采样点：字节依赖编码（mp3 / wav / opus 不同），采样点依赖采样率，
只有毫秒在跨格式时是同一个数。

## 上传：三步

```
1. POST /v1/audio-sources            → {id, uploadUrl, partSize}
2. PUT  /v1/audio-sources/{id}/parts/{n}   每片一次，序号从 1 开始
3. POST /v1/audio-sources/{id}/complete    {totalParts, sha256}
```

- 分片大小取 `partSize`（字段名不是 `uploadPartSize`），客户端不要自己定
- 断点续传：`GET /v1/audio-sources/{id}/parts` 列出已上传的序号，跳过它们
- `sha256` 是**整个文件**的十六进制摘要，不是分片的；算错会返回 409 且不建任务
- `complete` 返回 202 表示只是**入队**，转写是异步的

## 回放：不要整段下载

```
GET /v1/transcripts/{id}/playback   → {audioSourceId, offsetMs, absoluteTime}
GET /v1/audio-sources/{audioSourceId}/content
    Header: Range: bytes=<start>-<end>
```

`playback` 只给定位信息，不返回音频。点一句播一句时，用 Range 请求拉目标区段即可，
不要为了听一句话下载整个文件。

音频总长度可以用 `GET /v1/audio-sources/{id}/waveform?buckets=N` 的响应拿（含 `durationMs`），
顺便拿到了波形可以直接画出来。

## 检索

```json
POST /v1/search
{"query": "上周三说的预算", "topK": 8}
```

响应里 `appliedRange` 是**服务端实际用的时间范围**：

- 请求显式传了 `from`/`to` → 回显请求值，`label` 为「请求指定」
- 没传、但问句里有时间词（「上周三」）→ 回显解析结果，`label` 是命中的原文
- 都没有 → `null`

客户端应当把 `appliedRange` 显示出来（例如「已按 11-16~11-23 过滤」），
否则用户会以为搜的是全部数据。解析不出来时不要自己猜时间。

每条命中带 `source`（`vector` / `term` / `both`）与 `score`。`score` 是融合分，不是概率，
不要当百分比显示。

## 会话：SSE

```
POST /v1/chat/sessions/{id}/messages
→ text/event-stream
```

事件用**空行分隔**，每块形如：

```
event: citation
data: {"transcriptId": 12, "absoluteTime": "...", "audioSourceId": 3, "audioStartOffset": 9016}
```

解析要点：

1. 按 `\n\n` 切块，不要按行切——`data` 里可能有转义换行
2. `data` 一定是一行 JSON（服务端保证不换行）
3. 事件顺序：若干 `citation` → 若干 `token` →（可选）`action_proposed` → `done`

| 事件 | 含义 | 客户端要做的事 |
| --- | --- | --- |
| `citation` | 一条可点击的出处 | 渲染成可点击行，点击后走 playback + Range |
| `token` | 答案文本增量 | 追加到气泡；**不要等 done 才渲染** |
| `action_proposed` | 待确认的写操作 | 显示确认/取消按钮，**不要自动执行** |
| `done` | 本轮结束 | `degraded=true` 时提示「这是原文片段，不是生成的答案」 |

`token` 事件不代表一定来自大模型：服务端没有配置模型时会用抽取式答案（也是通过
`token` 下发），所以客户端只需要一条渲染路径。

## 写操作必须先确认

任何会改数据的动作（改名、打标签）都走两步：

```
POST /v1/actions/{actionId}/confirm   → {status: done|failed, detail}
POST /v1/actions/{actionId}/cancel
```

- 提议有 5 分钟有效期，过期确认返回 409
- 同一会话只保留 1 个待确认提议：新提议会把旧的置为 `superseded`，
  再确认旧的返回 409（UI 上应替换掉那条卡片，而不是并排显示）
- 重复确认返回 409（服务端有并发保护），UI 上要禁用按钮而不是重试
- `status=failed` 是 HTTP 200，说明「确认了但执行失败」，`detail` 里有原因

## 导出：异步

```
POST /v1/jobs        {"jobType": "export", "from": ..., "to": ..., "includeAudio": true} → 202 {id, status: pending}
GET  /v1/jobs/{id}   轮询，直到 status 为 done / failed
GET  /v1/jobs/{id}/download
```

产物是 zip，结构见 [M6](../docs/plan/M6.md)：

```
manifest.json          导出时间、筛选条件、条数、字段说明、单源清单
transcripts.jsonl      一行一条（不是 JSON 数组）
speakers.json          人员库快照，含 isPlaceholder
audio/{sourceId}/      原始音频（includeAudio=true 时）
sources/{sourceId}/    srt / vtt 字幕
```

字幕时间轴是**音频内偏移**（从 00:00:00 开始），不是绝对时间。
产物保留 7 天，过期后 `status` 变 `expired`，下载返回 410。

单次导出上限 20 GB，超出时任务失败并提示按时间范围分段。

下载需要带鉴权头，所以别用 `<a href>` 直接点，要走带 header 的请求再落地成文件。

## 删除：先 dryRun

```json
POST /v1/deletions {"from": "...", "to": "...", "dryRun": true}
→ {"affectedAudioSources": 3, "affectedTranscripts": 96, "purgeTaskCount": 0}
```

- 条件全空会被拒绝（防止误清空）
- **`dryRun` 默认 true**：漏传只会预览，真删必须显式写 `"dryRun": false`。
  规格要求「先把影响条数展示给用户」是必经步骤，不是可选项
- `dryRun` 不建任何任务、不动数据
- 真正删除时：主库立即生效，对象存储与向量库由后台任务清理；清理失败会留下
  `failed` 状态的任务，可通过日志排查
- 这个操作不可撤销，UI 必须二次确认并把影响范围摆在按钮旁边

## 已知不支持

| 端点 | 情况 |
| --- | --- |
| `POST /v1/jobs` `jobType=summarize` | 501，需要接 LLM |
| `POST /v1/deletions` 的 `tagId` / `speakerId` | 501，语义与风险未定 |
| `GET /v1/transcripts` 的 `tagId` | 已支持，返回标签时间所在的**那一条**转写 |

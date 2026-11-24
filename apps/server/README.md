# apps/server

服务端主服务。技术栈决策见 [001 服务端技术栈](../../docs/decisions/001-backend-stack.md)。

## 结构

```
apps/server/
├── pyproject.toml          依赖、ruff、mypy、pytest 配置
├── dev_local.py            零外部依赖的演示入口（内存仓储 + 真模型）
├── collect_pred.py         把服务端转写导出成 evaluate.py 的输入
├── evaluate_search.py      M3 检索问答集与召回跑分
├── eval/qa.jsonl           50 条检索问答基线
├── src/qarecorder/
│   ├── main.py             应用工厂与 Resources 容器
│   ├── config.py           环境变量配置
│   ├── worker.py           转写 worker（PG SKIP LOCKED 取任务）
│   ├── purge.py            跨库清理 worker
│   ├── actions.py          待确认动作执行器
│   ├── export.py           导出产物生成（zip: srt/vtt/txt/json + 音频）
│   ├── api/
│   │   ├── errors.py       RFC 7807 problem+json
│   │   ├── deps.py         Bearer 鉴权
│   │   ├── health.py       /healthz、/v1/me
│   │   ├── audio.py        音频源与分片上传
│   │   ├── transcript.py   转写列表、PATCH、playback、波形
│   │   ├── search.py       语义检索
│   │   ├── deletion.py     按范围删除
│   │   ├── jobs.py         导出任务与下载
│   │   ├── terminology.py  术语表
│   │   ├── tags.py         时间点标签
│   │   ├── speakers.py     说话人与合并
│   │   ├── chat.py         会话与 SSE 消息流
│   │   └── actions.py      提议的确认与取消
│   ├── audio/              解码、VAD、分段、波形
│   ├── transcribe/         切句、ASR、管线
│   ├── retrieval/          embedding、向量索引、检索、时间意图
│   ├── generation/         答案生成（抽取式 / OpenAI 兼容）+ 引用强制
│   ├── speaker/            声纹聚类算法
│   ├── repositories/       RDB 仓储（PG + 内存两套实现）
│   └── storage/            对象存储（S3 + 内存两套实现）
└── tests/
```

## 本地运行

```bash
cd apps/server
uv sync --extra dev
uv run pytest                      # 全部用例，无需 Docker
uv run uvicorn qarecorder.main:app --reload
```

### 不依赖任何服务的演示

```bash
uv run python dev_local.py
```

用内存仓储与内存对象存储 + 真实 ASR 起服务，不连 PostgreSQL / MinIO。数据在进程退出后清空。
然后用浏览器打开下面任一页面：

| 页面 | 用途 |
| --- | --- |
| [dev-console.html](../../tools/dev-console.html) | 上传音频、看转写、点击回放 |
| [timeline.html](../../tools/timeline.html) | 波形 + 按小时分组、播放跟随高亮、就地改错字 |
| [tools/search.html](../../tools/search.html) | 语义检索：问一句话，找到原话并直接播放 |
| [library.html](../../tools/library.html) | 库管理：删除范围预览（dryRun）、导出下载、标签 |
| [speakers.html](../../tools/speakers.html) | 说话人：建档、改名转正、合并、看声纹样本 |
| [annotate.html](../../tools/annotate.html) | 逐句校对、标说话人、导出 `golden.jsonl` 给评测用 |

## 测试分层

| 层 | 依赖 | 说明 |
| --- | --- | --- |
| 单元 | 无 | 路由走内存仓储与内存存储，覆盖状态机与校验 |
| 集成 | moto + pgserver | 假 S3 走真实 boto3，嵌入式 PostgreSQL 16 跑真实迁移 |

集成测试用 `-m integration` 单独跑。两者都不需要 Docker：moto 是 Python 进程，pgserver 自带 PostgreSQL 二进制。

## 约定

- 配置全部走环境变量，命名与 `infra/.env.example` 一致
- 错误统一 `application/problem+json`，不返回 FastAPI 默认的 `{"detail": ...}`
- `/healthz` 在依赖不可用时返回 `degraded` 但仍是 200：监控看 `dependencies` 字段
- 鉴权当前是固定 token，`require_user` 是唯一替换点

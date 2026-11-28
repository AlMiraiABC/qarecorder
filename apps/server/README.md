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

## OpenAPI 文档

API 以 FastAPI 路由和模型为唯一来源。安装开发依赖后，在本目录执行：

```powershell
uv sync --frozen --extra dev
uv run --frozen python export_openapi.py
# 可选：导出到其他位置
uv run --frozen python export_openapi.py --output openapi.local.yaml
```

默认更新 [api/openapi.yaml](../../api/openapi.yaml)，无需启动应用生命周期、数据库或模型，不要手工修改该生成文件。CI 会重新导出并检查差异，单元测试比较完整规范。接口修改后应一起提交导出结果。

服务运行时，`/openapi.json` 提供同源规范，`/docs` 为 Swagger UI，`/redoc` 为 ReDoc。不再依赖 Node.js / Bun 或预生成 TypeScript 类型。生成器不会自动补全代码中未声明的响应和协议细节，参见 [客户端接入指南](../../api/CLIENT.md)。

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

### NVIDIA GPU 转写（Windows）

正式 STT 为 `Qwen/Qwen3-ASR-1.7B`，默认 CPU / float32；GPU 推荐 float16。
时间戳由 `Qwen/Qwen3-ForcedAligner-0.6B` 在 CPU 上计算，给 ASR 预留显存。
三个入口均读取 `ASR_MODEL`、`ASR_ALIGNER_MODEL`、`ASR_DEVICE`、`ASR_COMPUTE_TYPE`。
PyTorch 2.9.1 CUDA 12.8 通过独立索引锁定（使用可访问的 SJTU 第三方镜像），需要兼容的 NVIDIA 驱动：

```powershell
uv sync --frozen --extra dev
$env:ASR_DEVICE = "cuda:0"
$env:ASR_COMPUTE_TYPE = "float16"
uv run python dev_pg.py
# 内存演示也可用：uv run python dev_local.py
```

也可在本目录未提交的 `.env` 中保存 `ASR_DEVICE=cuda`、`ASR_COMPUTE_TYPE=float16`，
重启服务生效。首次运行需要下载 ASR 与强制对齐两个模型，也可通过模型配置指定本地目录。
模型配置应使用 Qwen 模型 ID 或本地目录；计算类型使用适配设备的 `float32` / `float16`。
GPU 加速仅针对 ASR，不代表检索向量模型、VAD 或强制对齐也使用 GPU。
CUDA 初始化或推理失败会保留错误，不会静默切回 CPU。

### 转写中断恢复

worker 处理任务时持有 PostgreSQL 任务级会话锁。连接断开后锁自动释放，
其他 worker 会重新领取遗留的 `running` 任务；活跃任务不会被重复领取。
恢复仍受重试上限约束，转写按整音频源事务覆盖写入，不会累积重复文本。
正常停止时会等待后台推理与写入结束后再释放任务锁。

每个并行 worker 占用一个长连接，连接池需要额外预留查询与写入连接。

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

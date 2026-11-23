# 001 服务端技术栈

状态：**已确认**（2026-11-23）
选定：Python + FastAPI，单体起步，STT 后续拆分
影响：M0 工程规范、CI、目录结构

## 背景

[M0](../plan/M0.md)～[M6](../plan/M6.md) 定义了服务端要做的事。按性质归成四类，它们的诉求并不相同：

| 类别 | 具体职责 | 特征 |
| --- | --- | --- |
| HTTP 接口 | 上传、CRUD、SSE 流式、鉴权 | I/O 密集，并发连接多，长连接（SSE）要稳 |
| 媒体处理 | 解码归一、VAD、ASR、时间对齐 | CPU 密集，依赖模型与音频库 |
| LLM 编排 | 事实抽取、查询改写、工具调用循环、引用校验 | 结构化输出 + 多轮校验，逻辑复杂 |
| 后台任务 | 转写、purge、export、summarize | 异步、可重试、需要进度 |

## 三个必须先接受的事实

**1. ASR 一定是 Python**

faster-whisper / Qwen3-ASR / Silero VAD / ECAPA-TDNN 这些只有 Python 生态，没有第二选择。这一块不需要讨论。

**2. PC 端是 Web，一定有 TypeScript**

[desktop.md](../client/desktop.md) 定了 Web + Tauri 包壳，前端就是 TS。这也不需要讨论。

**3. 真正要决定的只有一个：主服务用什么**

即「HTTP 接口 + LLM 编排 + 后台任务」这三块。媒体处理已经归 Python。

所以候选不是「Python vs TS vs Go 全栈」，而是「主服务语言」，且必须考虑它与既有两个语言的协作成本。

## 候选与评估

权重按项目实际情况定，不是通用权重：

| 维度 | 权重 | 说明 |
| --- | --- | --- |
| LLM 编排与结构化输出 | 高 | M3 的事实抽取、M6 的工具循环与引用校验，是本项目逻辑最复杂的部分 |
| 与 Python 的协作成本 | 高 | ASR 必然跨语言，调用方式、数据契约、部署耦合度都要算 |
| 类型安全与契约一致性 | 中 | OpenAPI 已定义，但运行时校验才是防线 |
| 并发与 SSE | 中 | SSE 长连接多，但单用户并发低 |
| 部署与运维 | 中 | 小团队，越少组件越好 |
| 上手与招人 | 高 | 团队不熟的语言，前面几项优势都会被抵消 |

### 对比

| | Python (FastAPI) | TypeScript (Node) | Go |
| --- | --- | --- | --- |
| LLM 编排 | 最强：官方 SDK 齐全，Pydantic 做结构化输出与校验 | 强：Vercel AI SDK、官方 SDK 都成熟 | 一般：SDK 零散，结构化输出要手写映射 |
| 与 ASR 协作 | 同语言，可共用数据模型，初期甚至同进程 | 需跨进程/HTTP，共享类型要手工维护 | 同 TypeScript |
| 类型安全 | 运行时校验强（Pydantic），静态检查弱 | 静态强，运行时需额外 schema 校验 | 静态最强 |
| 并发与 SSE | asyncio 足够（I/O 密集） | 事件循环，SSE 天然合适 | 最好，goroutine 成本低 |
| 音频处理 | 完整（librosa / av / silero） | 弱，基本靠 ffmpeg 子进程 | 有库但生态小 |
| 部署体积 | 中等（镜像含依赖，模型另算） | 小 | 最小 |
| 与前端复用 | 无 | 可共享生成的类型定义 | 无 |

## 推荐：Python + FastAPI

四条理由，按权重排序：

**1. 与 ASR 同语言，省掉一整层跨语言契约**

转写结果要从 STT 服务流到主服务，涉及 `stt_text` 的字段、时间单位、幂等键。同语言时可以共用一个 `dataclass`/Pydantic 模型，字段改名编译器/校验器会报错。跨语言时这份契约只能靠文档和人工同步——而 [M1](../plan/M1.md) 的偏移单位、[M2](../plan/M2.md) 的声纹阈值都是已经踩过坑的地方，最容易在跨语言传递时走样。

**2. Pydantic 正好匹配本项目最需要校验的几处**

| 校验点 | 现有设计 | Pydantic 的作用 |
| --- | --- | --- |
| 事实抽取三元组 | 谓词必须取自词表 | 用 `Literal` 约束，越界直接拒绝 |
| 引用强制 | 每条 claim 必须有 citations | 模型校验 + 后置比对检索结果 |
| 查询改写输出 | 结构化字段 | 类型错位立即暴露 |
| SSE 事件 | 6 种事件类型 | 判别联合，构造时即校验 |

这些是「错了会产生脏数据」的地方，运行时校验比静态类型更有价值。

**3. 音频相关的兜底能力留在同一进程内**

即使 STT 拆出去，主服务仍要做简单音频处理：读容器头推元数据（[M5](../plan/M5.md) 的文件导入）、校验 sha256、算时长。Python 用 `wave`/`av` 几行搞定，Node 要起 ffmpeg 子进程。

**4. 少一门语言**

项目已经有三门语言在视野里（Python 做模型、TS 做前端、Kotlin 做 Android）。再加 Go，就是四门。小团队维护四门语言的构建、依赖、CI，成本被严重低估。

### 明确的代价

不掩饰：

- **性能不如 Go**，但这个项目是 I/O 密集型（数据库、LLM API、对象存储），asyncio 完全够。真正耗 CPU 的 ASR 在独立 worker 里。
- **静态类型弱**，靠 mypy + Pydantic 补，不如 Go 严格。
- **镜像更大**，但模型本来就占几个 G，多几十 MB 无所谓。

## 演进路线

不要一开始就拆微服务。

```
阶段一（M1～M3）：单体
  FastAPI 主服务
    ├── HTTP / SSE
    ├── 任务表消费者（asyncio + 数据库轮询）
    └── 内嵌 STT 调用（同进程 import faster_whisper）

阶段二（M4 之后）：拆出 STT
  FastAPI 主服务  ←→  STT worker（可独立扩容、可上 GPU）
```

拆分的判断依据：**STT 成为瓶颈或需要 GPU 时**才拆，不是一开始就拆。阶段一用数据库任务表 + asyncio 消费者，已经能支撑 [M1](../plan/M1.md) 的异步转写。

技术选型（阶段一）：

| 关注点 | 选择 | 理由 |
| --- | --- | --- |
| Web 框架 | FastAPI | 原生 async、自动 OpenAPI、SSE 支持 |
| 校验 | Pydantic v2 | 与 FastAPI 一体 |
| 数据库 | SQLAlchemy 2.0 async 或 asyncpg 裸写 | 表结构不复杂，裸写 SQL 也可控 |
| 任务队列 | 数据库表 + asyncio 轮询 | 已有 `transcription_job` / `purge_task` / `async_job`，不引入 Redis/RabbitMQ |
| 向量库 | qdrant-client | 官方 |
| 图库 | neo4j 官方驱动 | 官方 |
| 对象存储 | boto3 | S3 兼容，MinIO 通用 |
| 日志 | structlog | 结构化，便于查询日志分析 |
| 依赖管理 | uv | 快，锁文件可靠 |

**不引入消息队列**是刻意的：三类任务都已经设计了数据库表，加 Redis 只是多一个要运维的组件，而当前量级（单用户几十条任务）数据库轮询完全够。等到轮询延迟成为问题时再换。

## 什么情况下应该推翻这个推荐

| 情况 | 结论 |
| --- | --- |
| 团队完全不熟 Python，但熟 TS | 选 TypeScript。熟悉度的收益大于同语言协作的收益，但要把 STT 的跨语言契约写死并加契约测试 |
| 预期单机要扛上千并发 SSE | 选 Go。asyncio 在长连接数上不如 goroutine |
| 已有成熟的 Go/Java 基础设施与部署流水线 | 跟着现有栈走 |

## 对现有文档的影响

| 文档 | 需要的改动 |
| --- | --- |
| [M0](../plan/M0.md) | 补 Python 工程规范：目录结构、lint（ruff）、类型检查（mypy）、测试（pytest） |
| [plan.md](../plan.md) | 里程碑里补「技术栈」一行 |
| [openapi.yaml](../../api/openapi.yaml) | 不变，契约与语言无关 |
| [CI](../../.github/workflows/ci.yml) | `validate` job 增加 ruff / mypy / pytest |

## 结论

选定 **Python + FastAPI，单体起步，STT 后续拆分**。

一句话理由：项目最复杂的部分（LLM 编排与结构化校验）在 Python 生态最强，而唯一必须用 Python 的部分（ASR）也在这里——把两件事放在同一种语言里，比省下的那点性能更值钱。

## 落地情况

工程骨架已建立并验证，见 [apps/server](../../apps/server/README.md)：

- 目录结构、`pyproject.toml`（ruff / mypy / pytest 配置）
- 健康检查、`problem+json` 错误处理、Bearer 鉴权
- 单元测试接入 CI

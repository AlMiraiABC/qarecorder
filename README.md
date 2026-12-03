# QARecorder

智能自动语音记录工具：录音 → 转写 → 认人 → 入库 → 提问。

当前状态：**设计完成，服务端主体可运行，首版目标为本机 PC 浏览器可用版**。无需 Docker 即可跑通「上传 → 解码 → 分段 → 转写 → 校对／手工标注说话人 → 检索 → 回放 → 打标签 → 导出 → 删除」的闭环。已有抽取式答案、可配置的 LLM 生成器与独立声纹聚类算法；完整智能体工具循环、自动声纹提取与认人管线、移动端和硬件尚未完成。已有代码不等于通过真实录音或部署验收，首版范围见 [执行计划](docs/plan.md)。

## 目录

| 路径 | 内容 |
| --- | --- |
| [docs/](docs/) | 需求、架构、数据库、隐私与各里程碑实施计划 |
| [apps/server/](apps/server/) | 服务端（FastAPI），含不依赖 Docker 的本地演示入口 |
| [infra/](infra/) | 本地开发环境、数据库迁移、Qdrant / Neo4j 初始化 |
| [api/](api/) | FastAPI 生成的 OpenAPI 文档、[客户端接入指南](api/CLIENT.md) |
| [infra/scripts/](infra/scripts/) | Python 迁移执行、初始化、冒烟检查（uv 管理） |
| [tools/](tools/) | 单文件 HTML 页面，浏览器直接打开（见下方「本地试用」） |
| [experiments/](experiments/) | 一次性技术验证，不进入产品代码 |
| [AGENTS.md](AGENTS.md) | AI 编码 Agent 的项目开发规范 |

服务端技术栈已确认为 Python + FastAPI，当前实现集中在 `apps/server/`；移动端、独立桌面工程与拆分服务仍属规划。PC 功能现由 `tools/` 下的浏览器页面提供，尚非统一产品入口。规划见 [docs/plan.md](docs/plan.md)。

## 快速开始

需要 Docker Desktop 与 [uv](https://docs.astral.sh/uv/)，不需要 Node.js / Bun。

```bash
# 1. 启动四服务
cd infra
cp .env.example .env
docker compose up -d

# 2. 返回仓库根目录
cd ..

# 3. 安装基础设施工具并应用数据库迁移
uv sync --frozen --directory infra
uv run --frozen --directory infra python scripts/migrate.py

# 4. 初始化向量库
uv run --directory infra python scripts/init_qdrant.py

# 5. 初始化图库
cat infra/neo4j/001_constraints.cypher | docker compose -f infra/docker-compose.yml exec -T neo4j \
  cypher-shell -u neo4j -p qarecorder123 -f -
cat infra/neo4j/002_predicates.cypher | docker compose -f infra/docker-compose.yml exec -T neo4j \
  cypher-shell -u neo4j -p qarecorder123 -f -

# 6. 冒烟检查（临时写入数据库验证级联，测试数据始终回滚）
uv run --frozen --directory infra python scripts/smoke.py
```

## 可用命令

| 命令 | 说明 |
| --- | --- |
| `uv run --frozen --directory infra python scripts/migrate.py` | 按序应用 `infra/migrations`，幂等，每份迁移与执行记录原子提交 |
| `uv run --frozen --directory infra python scripts/smoke.py` | 检查四服务连通性、全部迁移状态、Qdrant 集合、级联删除语义 |
| `uv run --frozen --directory infra python -m unittest discover -s scripts -p "test_*.py" -v` | 基础设施工具隔离单元测试，无需外部服务 |
| `uv run --frozen --extra onnx --extra dev --directory apps/server python export_openapi.py` | 从 FastAPI 路由和模型导出 `api/openapi.yaml`，无需启动外部服务 |

基础设施工具优先读取根目录 `.env`，不存在时读取 `infra/.env`，不覆盖进程环境变量。执行迁移或冒烟前请确认目标数据库；冒烟测试会消耗自增序列值，但不会保留测试记录。详细步骤见 [基础设施工具指南](infra/README.md)。

API 采用代码优先：修改服务端路由和模型后重新导出 OpenAPI，不手工编辑生成文件。运行中的服务通过 `/openapi.json` 提供规范，`/docs` 提供 Swagger UI，`/redoc` 提供 ReDoc。CI 检查导出文件与实现是否同步；不再生成 TypeScript 类型。

## 本地试用（无需 Docker）

有两种入口，区别只在**数据是否持久**：

服务端推理依赖必须显式四选一：`onnx`（CPU 默认支持路线）、`pytorch-cuda`、
`onnx-openvino`（Windows x64 插件）、`onnx-cuda`。`dev` 可与任一组合；不选推理 extra 的基线不提供完整转写依赖。
extra 不修改 `ASR_BACKEND=pytorch` 等运行参数；ONNX / CUDA / Intel 均须显式配置环境变量，
详见 [服务端依赖与硬件说明](apps/server/README.md#推理依赖四选一)。

可使用 [PowerShell 安装脚本](scripts/install-deps.ps1) 或 [Bash 安装脚本](scripts/install-deps.sh)，
必填参数为上述四个后端之一，可选安装开发依赖：

```powershell
.\scripts\install-deps.ps1 onnx-openvino -Dev
```

```bash
bash scripts/install-deps.sh onnx --dev
```

脚本检查 PATH 中的 `uv`，缺失时提示安装地址并退出，不自动安装 uv。
随后按脚本位置定位并进入 `apps/server`，执行 `uv sync --frozen --extra <后端>`；
`-Dev` / `--dev` 额外添加 `--extra dev`。可从任意工作目录通过脚本路径调用，安装失败会返回非零退出码。
默认同步服务端 `.venv`；若需独立后端环境，请在调用前设置 `UV_PROJECT_ENVIRONMENT`，脚本保留该设置。
脚本只安装依赖，不启动服务、不执行迁移、不运行模型，也不会设置 ASR 运行配置。
运行脚本可能按 uv 的默认行为下载所需 Python 及依赖。

| 入口 | 关系库 | 对象存储 | 重启后 | 依赖 |
| --- | --- | --- | --- | --- |
| `dev_local.py` | 内存 | 内存 | 数据全丢，要重传重转 | 推理 extra，无外部服务 |
| `dev_pg.py` | 真实 PostgreSQL 16 | 本地文件 | **数据都在** | 推理 extra + `--extra dev`（pgserver） |

### 持久模式（推荐用于持续开发）

```bash
cd apps/server
uv sync --frozen --extra onnx --extra dev
uv run --frozen --extra onnx --extra dev python dev_pg.py # 首次会自动初始化 PG 并应用迁移
```

数据落在 `apps/server/.devdata/`（PG 数据目录 + 落盘音频），删掉该目录即清空重来。
它的额外价值是开发时就跑**生产用的 SQL**：`Pg*Repo` 平时只在集成测试里被验证，
用内存实现写查询等于看不到 `jsonb` 比较、`FOR UPDATE SKIP LOCKED`、时区与行值翻页的真实行为。

### 零依赖模式

```bash
cd apps/server
uv run --frozen --extra onnx python dev_local.py # 监听 127.0.0.1:8000，token=dev-token
```

不依赖 PostgreSQL / Qdrant / Neo4j / MinIO，ASR 使用本地 Qwen3-ASR-1.7B，时间戳由 Qwen3-ForcedAligner-0.6B 提供，
但数据在进程退出后丢失，仅适合快速看效果。

服务起来后，直接用浏览器打开下面任一页面（页面通过 CORS 直连 8000 端口）：

| 页面 | 用途 |
| --- | --- |
| [tools/dev-console.html](tools/dev-console.html) | 分片上传音频、按任务 ID 跟踪转写、分页浏览并播放 |
| [tools/timeline.html](tools/timeline.html) | 时间线 + 波形，播放跟随高亮，就地改错字、选择说话人（先在人员管理中新建，再加载时间线） |
| [tools/search.html](tools/search.html) | 语义检索：问一句话，找到原话并直接播放 |
| [tools/library.html](tools/library.html) | 库管理：删除范围预览（dryRun）、导出下载、打标签并查看命中句 |
| [tools/speakers.html](tools/speakers.html) | 说话人：建档、改名转正、合并（不可撤销，有确认弹窗）、看声纹样本 |
| [tools/chat.html](tools/chat.html) | 问答：流式答案、点引用直接播放、写操作确认 |
| [tools/annotate.html](tools/annotate.html) | 逐句校对并导出 `golden.jsonl`（含说话人标记），供 [experiments/asr-spike](experiments/asr-spike/) 评测 |
| [tools/blind-annotate.html](tools/blind-annotate.html) | 本地盲标音频，不显示 ASR 转写，标记句子时间并导出独立 `golden.jsonl` |
| [tools/review.html](tools/review.html) | 教师结果人工校验：按 ID 跳转 offset 播放、逐条校对、本机暂存和草稿／最终 JSONL 导出 |

人工校验页面直接打开即可，无需服务端。导入提取的 `review.jsonl`，再选择同名摘录音频（可多选），
或切换完整原录音模式并选择原文件。每条记录保留独立 ID；开始／结束输入为摘录内毫秒，
最终 `human-reviewed.jsonl` 的 `startMs`／`endMs` 自动换算成原录音毫秒。
校对文字或时间修改后需要重新勾选确认；全部记录确认后才允许最终导出。
非语音可明确排除，漏句可补充；跨边界句只填写摘录内听到的内容。
草稿可随时导出并重新导入，浏览器暂存不包含音频且不替代文件备份。
最终文件用于分别比较教师和项目结果；高差异抽样不代表全录音平均准确率。

内存实现的数据在进程退出后丢失，仅供本地调试与演示。
关闭页面后可通过上传时显示的任务 ID 重新查询转写状态；持久化模式下任务保留于本地数据库。
转写 worker 使用 PostgreSQL 会话锁区分活跃任务与中断遗留任务；服务重启后自动重新领取中断任务，达到重试上限则明确失败。
开发控制台默认使用文件修改时间作为录音起点，可按实际情况修改；时长从音频元数据读取，无法读取时需手动填写。

## 设计要点

- 正文只存 PostgreSQL 一份，Qdrant 与 Neo4j 只存 embedding 与指针
- 偏移单位统一为毫秒，跨编码跨采样率一致
- 检索答案必须带引用，无法保证引用时降级为原文片段
- 删除走任务化异步清理，最终一致而非同步删除
- 删除不开放给智能体，避免模型误解指令造成不可逆误删
- 音源可抽象为 provider：文件导入、手机录音、外设共用同一条链路，外设是可选增强而非前提

详见 [docs/README.md](docs/README.md)。

## 进度

| 里程碑 | 设计 | 代码 |
| --- | --- | --- |
| M0 工程基座 | 完成 | 完成：compose、10 份迁移、Qdrant/Neo4j 初始化、Python 基础设施工具、CI 三个 job；`tests/test_contract.py` 保证生成的 OpenAPI 与路由和模型完整同步 |
| M1 转写闭环 | 完成 | 主体完成：分片上传、解码、VAD、切句、ASR、队列、回放、波形；长录音按窗口流式解码（内存不随录音时长增长）。**说话人标签未产出**（属 M2 diarization），评测待真实录音标注 |
| M2 声纹 | 完成 | 部分实现：说话人 CRUD（含占位转正）、合并、声纹样本读写、独立向量聚类算法。音频声纹提取、人员比对与自动回填未接通，阈值未标定 |
| M3 知识库 | 完成 | 部分实现：内存／Qdrant 向量索引、向量+术语两路召回、时间衰减、中文时间意图、词面重排；术语与标签 CRUD、按标签定位到句。事实抽取、图召回、cross-encoder、完整故障降级与孤儿对账未做 |
| M4 客户端 | 完成 | PC 浏览器功能页面已有，统一入口与产品化交付待完成；移动端未实现，分级场景与上传策略已定 |
| M5 设备接入 | 完成 | 音源抽象已在服务端实现；外设部分待硬件 |
| M6 智能体与合规 | 完成 | 部分实现：会话与消息、写操作提议→确认→执行状态机（含「新提议顶替旧的」）、按范围删除（`dryRun` 默认开启）、导出（`manifest.json`/`transcripts.jsonl`/`speakers.json`，7 天过期并自动清理）。抽取式与可配置 LLM 答案、引用校验及降级已有；上下文预算、摘要任务和工具循环未做，按标签／说话人删除与导出暂不支持 |

部署侧的三个缺口不在代码里，但会影响上线：**传输 TLS、音频静态加密、磁盘级加密**均未配置，
详见 [docs/privacy.md](docs/privacy.md) 的实现状态表。容器内跑明文协议是常规做法，
但必须有终结层；在补齐之前 `prod` 不该对外暴露端口。

剩余工作需区分功能缺口与验收缺口：

- **自动说话人链路（M2 → M1 回填）**：聚类算法已有，但声纹提取与 diarization 未接入转写管线，自动 `speaker_label` 仍未产出；首版允许手工标注。
- **真实录音质量（M1 评测）**：2026-11-28 用户报告已人工核验一段录音前 5 分钟的文字识别 CER，讯飞约 1%、Qwen3-ASR 约 6%，并确认该范围的人声识别通过基本测试（未提供量化正确率）；后 10 分钟未核对，Qwen 预测未留存。属于阶段性结果，不是完整验收或最终模型选型依据；复现评测、时间边界、覆盖率及长录音回放仍待完成，见 [M1 评测状态](docs/plan/M1.md#真实录音评测状态)。
- **生成与智能体（M6）**：正式入口可配置兼容 LLM 的生成器，未配置时用抽取式答案；两个开发入口使用抽取式生成器。真实模型效果、完整工具循环与总结仍未完成验收或实现。
- **PC 首版交付**：统一浏览器入口、可重复安装启动、配置与故障说明、数据保护说明及实际验收记录仍需收尾；跨页完整性、重启恢复与错误恢复需逐项验证。
- **移动端与硬件（M4/M5）**：仍属后续范围，不作为当前 PC 首版的验收前置。

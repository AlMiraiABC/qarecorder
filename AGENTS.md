# QARecorder Agent 开发规范

本文面向在 QARecorder 仓库中工作的 AI 编码 Agent，说明项目结构、开发环境、常用命令和必须遵守的工程约束。本文只记录已由仓库文件确认的信息；实现状态以代码为准，规划与设计细节以相关文档为准。

## 项目概览

QARecorder 是智能自动语音记录工具，主要链路为录音、转写、说话人管理、检索和回放。服务端主体可运行，但 README 中标注的未实现或部分实现功能不能描述成已完成。

| 路径 | 用途 |
| --- | --- |
| `apps/server/` | Python FastAPI 服务端，包含本地演示入口 |
| `api/` | OpenAPI 契约、客户端接入说明和生成的 TypeScript 类型 |
| `infra/` | 本地开发环境、数据库迁移及服务初始化 |
| `infra/scripts/` | uv 管理的 Python 迁移执行、初始化和冒烟检查 |
| `docs/` | 架构、工作流、隐私约束及里程碑设计 |
| `tools/` | 可直接在浏览器打开的本地调试页面 |
| `experiments/` | 一次性技术验证，不属于产品代码 |

`apps/` 与 `services/` 的其他部分仍属规划；不要因文档中的目标目录而假定它们已经实现。

## 环境与依赖

- Python 服务端要求 Python 3.11 或更高版本。依赖和开发工具定义在 `apps/server/pyproject.toml`，使用 **uv** 管理 Python 环境和依赖。
- ASR 实验与 Qdrant 初始化脚本也分别在 `experiments/asr-spike/`、`infra/` 使用 `pyproject.toml` 和 `uv.lock` 管理依赖。
- Python 环境与脚本统一使用 **uv**。Node.js / Bun 工具链与 TypeScript 类型生成已移除，OpenAPI 从 FastAPI 路由和模型直接生成。
- 三个 Python 包各有自己的 `pyproject.toml` 与 `uv.lock`（`apps/server/`、`experiments/asr-spike/`、`infra/`）。改动某处依赖后必须在对应目录重新 `uv lock`，否则 `uv sync --frozen` 会失败。
- 不要手工编辑任一 `uv.lock`，它们只能由 `uv lock` 生成。CI 用 `uv sync --frozen` 校验一致性。
- Docker Compose 用于启动完整的本地依赖服务。服务端另有纯内存演示模式，不需要 Docker、PostgreSQL、Qdrant、Neo4j 或 MinIO。

## 安装与运行

### OpenAPI 文档与基础设施工具

在仓库根目录执行：

```bash
uv run --frozen --extra dev --directory apps/server python export_openapi.py
```

常用脚本如下：

| 命令 | 作用 | 前置条件 |
| --- | --- | --- |
| `uv run --frozen --directory infra python -m unittest discover -s scripts -p "test_*.py" -v` | 基础设施工具单元测试 | 不需要 Docker 或外部服务 |
| `uv run --frozen --directory infra python scripts/migrate.py` | 按序应用数据库迁移 | 需要配置并运行目标数据库 |
| `uv run --frozen --directory infra python scripts/smoke.py` | 检查服务连通性、迁移状态和数据服务 | 需要完整本地依赖服务 |
| `uv run --frozen --extra dev --directory apps/server python export_openapi.py` | 从服务端导出 OpenAPI YAML | 修改路由和模型后执行 |

### Python 服务端（本地内存模式）

在 `apps/server/` 目录执行：

```bash
uv sync --extra dev
uv run python dev_local.py
```

本地入口监听 `127.0.0.1:8000`，开发 token 为 `dev-token`。内存实现的数据会在进程退出后丢失，仅用于本地调试和演示。

### 完整本地依赖服务

按 README 的步骤，在 `infra/` 目录准备 `.env` 并启动 Docker Compose 服务，然后回到仓库根目录运行迁移、初始化脚本和冒烟检查。不要在没有确认目标环境的情况下运行可能修改或删除数据的命令。

## 修改与验证流程

1. 先查看目标代码、相关测试，以及 `docs/`、`api/` 中对应的设计或契约；确认功能当前的实现状态。
2. 查找并沿用现有模块边界、命名、错误处理和测试模式。优先做满足需求的最小改动，不顺手重构无关代码。
3. API 采用代码优先：服务端路由和模型是唯一来源。修改后执行 OpenAPI 导出命令并提交 `api/openapi.yaml`，不要手工编辑生成文件。不再维护预生成的 TypeScript 类型。
4. 为行为变更补充针对性测试。先运行覆盖改动的最小检查；服务端测试从 `apps/server/` 执行 `uv run pytest`，Python 静态检查可用 `uv run ruff check .` 和 `uv run mypy src`。涉及 API 时导出 OpenAPI 并运行 `tests/test_contract.py`；涉及基础设施工具时运行上表的 uv 单元测试。迁移执行与冒烟检查使用 `uv run --frozen --directory infra python scripts/migrate.py` / `scripts/smoke.py`，仅在确认目标数据库后执行。OpenAPI / SQL 静态校验脚本已移除。
5. 报告实际修改内容和实际运行过的验证；若测试未运行或因环境受阻，明确说明原因，不要声称验证通过。
6. **Git 提交由 Agent 主动完成**：每完成一个可验证的功能点（测试通过、lint 与类型检查干净），自行 `git add` 并提交，不需要等待用户指令。约定：
   - 一个提交只做一件事，提交信息说明**为什么**改，而不只是改了什么
   - 提交前必须实际跑过覆盖该改动的检查；验证不过不要提交，也不要用 `--no-verify` 绕过
   - 不要把无关改动混进同一个提交；发现独立问题（如时间脆弱测试）单独一个提交
   - 不执行 `push`、`rebase`、`reset --hard`、强推等会影响远端的操作，除非用户明确要求

## 本地运行入口

| 入口 | 存储 | 用途 |
| --- | --- | --- |
| `apps/server/dev_local.py` | 全内存 | 零依赖看效果，重启即丢 |
| `apps/server/dev_pg.py` | pgserver + 本地文件 | 持久化开发，走生产 SQL |

`dev_pg.py` 的数据在 `apps/server/.devdata/`（已被 .gitignore 排除）。它启动时会确保存在
`app_user.id=1`，因为固定 token 鉴权直接返回该 id，而所有业务表的 `user_id` 都有外键约束——
内存实现不校验外键，这个缺口只在真实库下暴露。

## 必须保持的工程约束

- **用户数据隔离：** 涉及用户数据的查询和写入必须保留现有 `user_id` 隔离与归属校验，不得因重构或新增入口绕过。
- **时间单位：** 音频偏移统一使用毫秒；不要混用秒和毫秒。
- **检索回答：** 回答中的事实必须能够由检索结果支持并提供引用；无法保证引用时遵循现有降级行为，不要臆造内容。
- **写操作与删除：** 遵循现有的确认和删除流程。删除不可逆；不要把删除加入智能体工具，也不要绕过 dry-run 预览或异步清理机制。
- **错误可见：** 对数据清理、导出和外部服务失败，不得用成功形态或静默默认值掩盖问题；保留仓库现有的错误状态与诊断信息。
- **设计与实现分开：** 对尚未接入的服务或尚未实现的能力，不得添加未经验证的依赖假设；需要扩展时先确认对应契约和实现边界。

## 参考资料

- [README.md](README.md)：目录、快速开始、命令和当前里程碑状态
- [docs/README.md](docs/README.md)：设计文档索引
- [docs/privacy.md](docs/privacy.md)：隐私、用户控制权及相关实现状态
- [api/openapi.yaml](api/openapi.yaml)：API 契约
- [apps/server/pyproject.toml](apps/server/pyproject.toml)：Python 版本、依赖和工具配置
- [apps/server/export_openapi.py](apps/server/export_openapi.py)：从 FastAPI 导出 OpenAPI 文档

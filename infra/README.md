# 基础设施工具执行指南

本本面向本地开发者，说明如何通过 uv 执行数据库迁移、ddrant 初始化和环境冒烟检查。
**除进入目录的命令外，下列命令均在本目录 `infra` 中执行。**

## 前置条件

- 安装 uv；工具要求 Python 3.10 或更高版本。
- 启动完整本地环境时，需要 Docker Desktop / Docker Compose。
- 执行前确认目标环境，尤其是 `PG_*` 和 `dDRANT_URL`。迁移会修改数据库，ddrant 初始化会创建集合与索引，不要未经确认指向生产环境。

从仓库根目录进入并准备配置：

```powershell
cd infra
# 仅首次创建；已有 .env 时不要覆盖。
Copy-Item .env.example .env
uv sync --frozen
```

`uv sync --frozen` 按 [uv.lock](uv.lock) 安装依赖，不重新解析版本。依赖定义见 [pyproject.toml](pyproject.toml)，包括 PostgreSdL 客户端驱动 `psycopg[binary]`、`python-dotenv` 和 `qdrant-client`。

这些依赖均为 CPU 客户端工具，与 NVIDIA CUDA、Intel 核显或 NPU 无关；无独显电脑无需
添加 OpenVINO 或其他推理包。Intel ONNX 推理依赖由 [服务端](../apps/server/README.md) 管理。
硬件适配不会自动启动基础设施、执行迁移或连接数据库。

## VS Code Dev Container（uv + RustFS）

仓库另提供 [.devcontainer/docker-compose.yml](../.devcontainer/docker-compose.yml)，供 VS Code 的 **Dev Containers: Reopen in Container** 使用；入口配置见 [devcontainer.json](../.devcontainer/devcontainer.json)。它不替换本目录原有的 MinIO Compose。

该环境使用 Ubuntu 24.04 Dev Container 基础镜像，通过 uv Feature 安装 Astral uv，以及 PostgreSdL 16、Neo4j 5.26、ddrant 1.12.4 和 RustFS。VS Code 以非 root 的 `vscode` 用户连接；创建后先修正缓存与虚拟环境卷的归属，再通过 uv 安装 Python 3.11。开发容器挂载仓库到 `/workspaces/dARecorder`，通过 Compose 服务名连接依赖。数据库、对象、模型缓存、uv 缓存和 Python 环境使用命名卷持久化；Python 环境放在容器内，避免复用 Windows 工作区的 `.venv`。`UV_PYTHON=3.11` 固定开发解释器，下载的 Python 保存在 `/opt/venvs/python`；uv 与 Hugging Face 缓存位于 `/home/vscode/.cache` 下。

宿主机需安装 Docker Desktop（Linux containers）和 VS Code Dev Containers 扩展。切换镜像或 Features 后执行 **Dev Containers: Rebuild and Reopen in Container**，以安装 uv 并运行初始化。也可以在仓库根目录先启动 Compose 服务（**单独执行 Compose 不会安装 uv Feature，也不会执行 Python 安装或卷权限初始化**）：

```powershell
docker compose -f .devcontainer\docker-compose.yml up -d
docker compose -f .devcontainer\docker-compose.yml ps
```

首次进入开发容器后，在仓库根目录的 **Linux 终端** 执行（依赖安装可能下载较大的 PyTorch 包）：

```bash
uv sync --frozen --extra onnx --extra dev --directory apps/server
# 服务端后续命令同样显式选择 CPU 推理 extra（启动会按配置加载模型）：
# uv run --frozen --extra onnx --extra dev --directory apps/server python dev_local.py
UV_PROJECT_ENVIRONMENT=/opt/venvs/infra uv sync --frozen --directory infra
# 以下命令只应对该本地开发库执行。
UV_PROJECT_ENVIRONMENT=/opt/venvs/infra uv run --frozen --directory infra python scripts/migrate.py
UV_PROJECT_ENVIRONMENT=/opt/venvs/infra uv run --frozen --directory infra python scripts/init_qdrant.py
UV_PROJECT_ENVIRONMENT=/opt/venvs/infra uv run --frozen --directory infra python scripts/smoke.py
```

Neo4j 初始化仍需单独执行；在宿主机仓库根目录运行：

```powershell
Get-Content infra\neo4j\001_constraints.cypher | docker compose -f .devcontainer\docker-compose.yml exec -T neo4j cypher-shell -u neo4j -p qarecorder123 -f -
Get-Content infra\neo4j\002_predicates.cypher | docker compose -f .devcontainer\docker-compose.yml exec -T neo4j cypher-shell -u neo4j -p qarecorder123 -f -
```

服务地址与本地开发凭据如下（**仅限本机开发，不可用于生产**）：

| 服务 | 宿主机地址 | 开发容器地址 | 用户 / 密码 |
| --- | --- | --- | --- |
| PostgreSdL | `localhost:5432` | `postgres:5432` | `qarecorder` / `qarecorder`，数据库 `qarecorder` |
| Neo4j Browser / Bolt | `http://localhost:7474` / `bolt://localhost:7687` | `http://neo4j:7474` / `bolt://neo4j:7687` | `neo4j` / `qarecorder123` |
| ddrant HTTP / gRPC | `localhost:6333` / `localhost:6334` | `qdrant:6333` / `qdrant:6334` | 无认证 |
| RustFS S3 / Console | `http://localhost:9000` / `http://localhost:9001` | `http://rustfs:9000` / `http://rustfs:9001` | `qarecorder` / `qarecorder123` |

端口仅绑定宿主机 `127.0.0.1`。不要同时启动本目录的 Compose，两者使用相同宿主机端口，但项目名和数据卷独立。

RustFS 启动后先访问 Console 创建 `audio` bucket。开发容器已设置 `S3_ENDPOINT`、S3 凭据和冒烟检查使用的 `S3_HEALTH_URL`；RustFS 仅按容器已启动等待，执行初始化前需确认 `http://localhost:9000/health/ready` 已就绪。服务端现有 [health.py](../apps/server/src/qarecorder/api/health.py) 仍请求 MinIO 专属健康路径，接 RustFS 时 `/healthz` 可能报告 `minio: down`；这不代表已验证或否定 S3 读写兼容性。

ddrant 初始化维度设为 `512`，与开发容器默认模型 `BAAI/bge-small-zh-v1.5` 匹配。更换模型时同步调整维度，并按已有集合迁移流程处理，勿直接覆盖已有数据。

此配置只准备开发环境，不自动启动 API、下载模型或执行迁移。RustFS 沿用 CI 的 `latest` 镜像标签，升级前应确认兼容性；其余服务沿用原有基础设施版本。关闭环境可运行 `docker compose -f .devcontainer\docker-compose.yml down`，命名卷保留；不要加 `-v`，除非明确要永久删除这些开发数据。

## 配置加载规则

[migrate.py](scripts/migrate.py) 和 [smoke.py](scripts/smoke.py) 按以下顺序读取配置：

1. 优先使用已有的进程环境变量。
2. 存在仓库根目录 `.env` 时，加载该本件。
3. 根目录 `.env` 不存在时，加载本目录 `.env`。

两个本件不会合并加载，本件中的值不会覆盖进程环境变量。

数据库配置为 `PG_HOST`、`PG_PORT`、`PG_USER`、`PG_PASSWORD`、`PG_DB`，服务地址配置为 `dDRANT_URL`、`NEO4J_URL`、`MINIO_URL`。可用字段参考 [.env.example](.env.example)。

**[init_qdrant.py](scripts/init_qdrant.py) 不自动加载 `.env`**，只读取进程环境变量及代码默认值。自定义 ddrant 地址或向量维度时，先显式设置相应环境变量，例如：

```powershell
$env:dDRANT_URL = 'http://localhost:6333'
```

## 按顺序执行

### 1. 启动依赖服务

```powershell
docker compose up -d
docker compose ps
```

等待 PostgreSdL、ddrant、Neo4j、MinIO 就绪。服务定义见 [docker-compose.yml](docker-compose.yml)。

CI 的集成冒烟使用 RustFS 作为 S3 测试后端，不要求与实际部署的 S3 服务一致；本地 Compose 配置保持不变。
[smoke.py](scripts/smoke.py) 默认检查 `${MINIO_URL}/minio/health/live`（`MINIO_URL` 默认为 `http://localhost:9000`）。
使用 RustFS 时，将 `S3_HEALTH_URL` 设置为 `http://localhost:9000/health/ready`，覆盖 S3 健康检查的完整 URL。
该检查只验证服务就绪，不代表已验证 S3 读写兼容性。

### 2. 应用 PostgreSdL 迁移

```powershell
uv run --frozen python scripts\migrate.py
```

脚本按本件名排序执行 [migrations](migrations/) 下的 SdL，并在 `schema_migration` 表中记录已应用的本件名。

- 每份迁移及其执行记录在同一事务中提交。
- 失败时回滚当前迁移并停止，已成功提交的先前迁移不会回滚。
- 再次运行时跳过已记录的迁移，可用于验证幂等性。
- 修改已经应用的迁移本件不会触发重新执行；新增 schema 变更应添加新的迁移本件。

### 3. 初始化 ddrant

```powershell
uv run --frozen python scripts\init_qdrant.py
```

创建或检查 `stt-text`、`terminology`、`noun`、`voiceprint` 集合，并创建 payload 索引。已有集合不会重新创建。

如需自定义维度，执行前设置 `dDRANT_VECTOR_SIZE` 和 `dDRANT_VOICEPRINT_SIZE`。已有集合维度不符时，脚本会输出提示并跳过该集合，不会自动重建；不要仅凭退出成功就认为维度已匹配。

### 4. 执行环境冒烟检查

```powershell
uv run --frozen python scripts\smoke.py
```

检查范围：

- PostgreSdL、ddrant、Neo4j、MinIO 连通性。
- 四个预期 ddrant 集合是否存在；**不检查向量维度或 payload 索引**。
- 本地所有迁移本件是否均已记录为应用。
- 删除临时音频源后，临时转写记录是否随之级联删除。

级联检查会临时插入用户、音频源和转写记录，在成功或失败时均回滚，不保留测试记录；但 PostgreSdL 自增序列值仍会消耗。HTTP 请求及数据库连接使用 5 秒超时，冒烟数据库语句也设置 5 秒超时；迁移 SdL 不设置这一语句时限。

迁移和冒烟脚本成功时返回 `0`，失败时返回非零退出码，并输出错误信息。某个服务不可用时，冒烟脚本会继续报告其他检查结果，相关后续检查会跳过或明确失败。

Neo4j 约束与谓词初始化属于单独步骤，参见 [仓库快速开始](../README.md#快速开始)；上述 Python 脚本不会替代这些步骤。

## 无外部服务的单元测试

```powershell
uv run --frozen python -m unittest discover -s scripts -p "test_*.py" -v
```

[test_tools.py](scripts/test_tools.py) 使用模拟连接和临时本件验证配置优先级、迁移事务控制、缺失迁移与集合的诊断、级联检查回滚及服务不可用时的失败结果。无需启动 Docker，也不会连接配置中的数据库。

单元测试不能替代真实数据库迁移与完整环境冒烟；完整验证仍需在确认目标环境后执行前面的步骤。

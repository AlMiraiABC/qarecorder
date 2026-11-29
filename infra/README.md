# 基础设施工具执行指南

本文面向本地开发者，说明如何通过 uv 执行数据库迁移、Qdrant 初始化和环境冒烟检查。
**除进入目录的命令外，下列命令均在本目录 `infra` 中执行。**

## 前置条件

- 安装 uv；工具要求 Python 3.10 或更高版本。
- 启动完整本地环境时，需要 Docker Desktop / Docker Compose。
- 执行前确认目标环境，尤其是 `PG_*` 和 `QDRANT_URL`。迁移会修改数据库，Qdrant 初始化会创建集合与索引，不要未经确认指向生产环境。

从仓库根目录进入并准备配置：

```powershell
cd infra
# 仅首次创建；已有 .env 时不要覆盖。
Copy-Item .env.example .env
uv sync --frozen
```

`uv sync --frozen` 按 [uv.lock](uv.lock) 安装依赖，不重新解析版本。依赖定义见 [pyproject.toml](pyproject.toml)，包括 PostgreSQL 客户端驱动 `psycopg[binary]`、`python-dotenv` 和 `qdrant-client`。

## 配置加载规则

[migrate.py](scripts/migrate.py) 和 [smoke.py](scripts/smoke.py) 按以下顺序读取配置：

1. 优先使用已有的进程环境变量。
2. 存在仓库根目录 `.env` 时，加载该文件。
3. 根目录 `.env` 不存在时，加载本目录 `.env`。

两个文件不会合并加载，文件中的值不会覆盖进程环境变量。

数据库配置为 `PG_HOST`、`PG_PORT`、`PG_USER`、`PG_PASSWORD`、`PG_DB`，服务地址配置为 `QDRANT_URL`、`NEO4J_URL`、`MINIO_URL`。可用字段参考 [.env.example](.env.example)。

**[init_qdrant.py](scripts/init_qdrant.py) 不自动加载 `.env`**，只读取进程环境变量及代码默认值。自定义 Qdrant 地址或向量维度时，先显式设置相应环境变量，例如：

```powershell
$env:QDRANT_URL = 'http://localhost:6333'
```

## 按顺序执行

### 1. 启动依赖服务

```powershell
docker compose up -d
docker compose ps
```

等待 PostgreSQL、Qdrant、Neo4j、MinIO 就绪。服务定义见 [docker-compose.yml](docker-compose.yml)。

CI 的集成冒烟使用 RustFS 作为 S3 测试后端，不要求与实际部署的 S3 服务一致；本地 Compose 配置保持不变。
[smoke.py](scripts/smoke.py) 默认检查 `${MINIO_URL}/minio/health/live`（`MINIO_URL` 默认为 `http://localhost:9000`）。
使用 RustFS 时，将 `S3_HEALTH_URL` 设置为 `http://localhost:9000/health/ready`，覆盖 S3 健康检查的完整 URL。
该检查只验证服务就绪，不代表已验证 S3 读写兼容性。

### 2. 应用 PostgreSQL 迁移

```powershell
uv run --frozen python scripts\migrate.py
```

脚本按文件名排序执行 [migrations](migrations/) 下的 SQL，并在 `schema_migration` 表中记录已应用的文件名。

- 每份迁移及其执行记录在同一事务中提交。
- 失败时回滚当前迁移并停止，已成功提交的先前迁移不会回滚。
- 再次运行时跳过已记录的迁移，可用于验证幂等性。
- 修改已经应用的迁移文件不会触发重新执行；新增 schema 变更应添加新的迁移文件。

### 3. 初始化 Qdrant

```powershell
uv run --frozen python scripts\init_qdrant.py
```

创建或检查 `stt-text`、`terminology`、`noun`、`voiceprint` 集合，并创建 payload 索引。已有集合不会重新创建。

如需自定义维度，执行前设置 `QDRANT_VECTOR_SIZE` 和 `QDRANT_VOICEPRINT_SIZE`。已有集合维度不符时，脚本会输出提示并跳过该集合，不会自动重建；不要仅凭退出成功就认为维度已匹配。

### 4. 执行环境冒烟检查

```powershell
uv run --frozen python scripts\smoke.py
```

检查范围：

- PostgreSQL、Qdrant、Neo4j、MinIO 连通性。
- 四个预期 Qdrant 集合是否存在；**不检查向量维度或 payload 索引**。
- 本地所有迁移文件是否均已记录为应用。
- 删除临时音频源后，临时转写记录是否随之级联删除。

级联检查会临时插入用户、音频源和转写记录，在成功或失败时均回滚，不保留测试记录；但 PostgreSQL 自增序列值仍会消耗。HTTP 请求及数据库连接使用 5 秒超时，冒烟数据库语句也设置 5 秒超时；迁移 SQL 不设置这一语句时限。

迁移和冒烟脚本成功时返回 `0`，失败时返回非零退出码，并输出错误信息。某个服务不可用时，冒烟脚本会继续报告其他检查结果，相关后续检查会跳过或明确失败。

Neo4j 约束与谓词初始化属于单独步骤，参见 [仓库快速开始](../README.md#快速开始)；上述 Python 脚本不会替代这些步骤。

## 无外部服务的单元测试

```powershell
uv run --frozen python -m unittest discover -s scripts -p "test_*.py" -v
```

[test_tools.py](scripts/test_tools.py) 使用模拟连接和临时文件验证配置优先级、迁移事务控制、缺失迁移与集合的诊断、级联检查回滚及服务不可用时的失败结果。无需启动 Docker，也不会连接配置中的数据库。

单元测试不能替代真实数据库迁移与完整环境冒烟；完整验证仍需在确认目标环境后执行前面的步骤。

"""持久化本地开发服务（不需要 Docker）。

与 [dev_local.py](dev_local.py) 的区别只有存储：

| | dev_local.py | dev_pg.py |
| --- | --- | --- |
| 关系库 | 内存实现 | **真实 PostgreSQL 16**（pgserver 自带二进制） |
| 对象存储 | 内存 | **本地文件**（跨进程持久） |
| 重启后 | 数据全丢，要重传重转 | 数据还在 |
| 依赖 | 无 | `uv sync --extra dev`（pgserver） |

为什么值得多这一层：`Pg*Repo` 的 SQL 平时只在 `pytest -m integration` 里被验证，
开发时跑内存实现等于看不到真实行为（`jsonb` 比较、`FOR UPDATE SKIP LOCKED`、
时区、行值翻页）。用这个入口，写查询时立刻就能撞上真实语义。

    cd apps/server
    uv run python dev_pg.py

数据落在 `apps/server/.devdata/`（已在 .gitignore 里）。删掉该目录即清空重来。
"""

from __future__ import annotations

import asyncio
import sys
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import asyncpg
import uvicorn
from pgserver.postgres_server import get_server

from qarecorder.actions import ActionExecutor
from qarecorder.audio import SileroVad
from qarecorder.config import Settings
from qarecorder.export import ExportExpirySweeper, ExportWorker
from qarecorder.generation import ExtractiveGenerator
from qarecorder.main import Resources, create_app
from qarecorder.purge import PurgeWorker
from qarecorder.repositories import (
    PgAsyncJobRepo,
    PgAudioSourceRepo,
    PgChatRepo,
    PgPendingActionRepo,
    PgPurgeTaskRepo,
    PgSpeakerRepo,
    PgSttTextRepo,
    PgTagRepo,
    PgTerminologyRepo,
    PgTranscriptionJobRepo,
)
from qarecorder.retrieval import InMemoryVectorIndex, SearchService, create_embedder
from qarecorder.storage import FileStore
from qarecorder.transcribe import create_asr
from qarecorder.worker import TranscriptionWorker

HOST = "127.0.0.1"
PORT = 8000

DEV_DATA = Path(__file__).resolve().parent / ".devdata"
PG_DIR = DEV_DATA / "pg"
OBJECT_DIR = DEV_DATA / "objects"
MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "infra" / "migrations"


def _settings(uri: str) -> Settings:
    """把 pgserver 的连接信息写进 settings。

    `/healthz` 是按 settings 里的 DSN 去探活的，如果这里不写回，
    pgserver 明明可用也会被报成 postgres=down，等于健康检查说谎。
    """
    parsed = urlparse(uri)
    return Settings(
        api_token="dev-token",
        upload_part_size=1024 * 1024,
        cors_origins=["*"],
        # 中文默认时区：时间意图解析的「今天/昨天」按本地自然日算
        timezone="Asia/Shanghai",
        pg_host=parsed.hostname or "127.0.0.1",
        pg_port=parsed.port or 5432,
        pg_user=unquote(parsed.username or "postgres"),
        pg_password=unquote(parsed.password or ""),
        pg_db=(parsed.path or "/postgres").lstrip("/"),
    )


def _strip_transaction(sql: str) -> str:
    """迁移文件自带头尾 BEGIN/COMMIT，而这里已在外层事务里执行。"""
    body = sql.strip()
    lowered = body.lower()
    if lowered.startswith("begin"):
        body = body[body.index(";") + 1 :].lstrip()
        lowered = body.lower()
    if lowered.endswith("commit;"):
        body = body[: body.lower().rindex("commit;")].rstrip()
    elif lowered.endswith("commit"):
        body = body[: body.lower().rindex("commit")].rstrip()
    return body


async def apply_migrations(pool: asyncpg.Pool) -> tuple[int, int]:
    """按文件名顺序应用未执行的迁移，返回 (跳过数, 新应用数)。

    与 scripts/migrate.mjs 用同一张 `schema_migration` 表，两个入口可以混用：
    谁先跑都不会重复执行。
    """
    async with pool.acquire() as conn:
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migration (
                version    TEXT PRIMARY KEY,
                applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        applied = {
            row["version"]
            for row in await conn.fetch("SELECT version FROM schema_migration")
        }

    files = sorted(MIGRATIONS_DIR.glob("*.sql"))
    if not files:
        raise RuntimeError(f"未找到迁移文件：{MIGRATIONS_DIR}")

    skipped = 0
    ran = 0
    for path in files:
        if path.name in applied:
            skipped += 1
            continue
        body = _strip_transaction(path.read_text(encoding="utf-8"))
        async with pool.acquire() as conn, conn.transaction():
            await conn.execute(body)
            await conn.execute(
                "INSERT INTO schema_migration (version) VALUES ($1)", path.name
            )
        print(f"  apply  {path.name}")
        ran += 1
    return skipped, ran


async def ensure_dev_user(pool: asyncpg.Pool, *, user_id: int = 1) -> bool:
    """确保固定 token 对应的用户存在，返回是否新建。

    鉴权是占位实现：`require_user` 直接返回 `user_id=1`，没有注册流程。而所有业务表
    的 `user_id` 都带指向 `app_user` 的外键，于是库里缺这一行时，第一次写请求必然
    `ForeignKeyViolationError`。内存实现不校验外键，这个缺口在 dev_local 下看不到。

    放在这里而不是迁移里：生产环境的用户应由真实认证系统创建，不该把 id=1 写进 schema。
    """
    async with pool.acquire() as conn:
        if await conn.fetchval("SELECT 1 FROM app_user WHERE id = $1", user_id):
            return False
        await conn.execute(
            """
            INSERT INTO app_user (id, external_id, display_name, timezone)
            VALUES ($1, $2, $3, $4)
            """,
            user_id,
            "dev-local",
            "dev",
            "Asia/Shanghai",
        )
        # 显式给了主键，BIGSERIAL 的序列不会自动前进；不推一下，
        # 后续任何自增插入都会撞上 1 这个已占用的值。
        await conn.execute(
            """
            SELECT setval(
                pg_get_serial_sequence('app_user', 'id'),
                GREATEST((SELECT COALESCE(MAX(id), 1) FROM app_user), 1)
            )
            """
        )
    return True


async def build() -> tuple[Any, list[Any], Any]:
    """起 PG、跑迁移、组装 Resources，返回 (app, workers, pgserver 实例)。"""
    DEV_DATA.mkdir(parents=True, exist_ok=True)
    server = get_server(str(PG_DIR))
    uri = server.get_uri()
    pool = await asyncpg.create_pool(uri, min_size=1, max_size=8)

    skipped, ran = await apply_migrations(pool)
    print(f"迁移：跳过 {skipped} 份，新应用 {ran} 份")

    if await ensure_dev_user(pool):
        print("已建立开发用户 id=1（固定 token 鉴权需要它，否则外键必然失败）")

    settings = _settings(uri)
    stt_repo = PgSttTextRepo(pool)
    terminology = PgTerminologyRepo(pool)
    tag_repo = PgTagRepo(pool)
    speaker_repo = PgSpeakerRepo(pool)
    store = FileStore(OBJECT_DIR)
    export_jobs = PgAsyncJobRepo(pool)
    purge_tasks = PgPurgeTaskRepo(pool)

    embedder = create_embedder(settings)
    search_service: SearchService | None = None
    index = None
    if embedder is not None:
        index = InMemoryVectorIndex(model_id=embedder.model_id, dim=embedder.dim)
        search_service = SearchService(
            embedder=embedder,
            index=index,
            stt_repo=stt_repo,
            terminology=terminology,
            decay_alpha=settings.search_decay_alpha,
            decay_tau_days=settings.search_decay_tau_days,
        )

    res = Resources(
        audio_repo=PgAudioSourceRepo(pool),
        stt_repo=stt_repo,
        jobs=PgTranscriptionJobRepo(pool),
        store=store,
        asr=create_asr(settings),
        vad=SileroVad(
            min_silence_ms=settings.vad_min_silence_ms, model_path=settings.vad_onnx_path,
        ),
        search=search_service,
        purge_tasks=purge_tasks,
        export_jobs=export_jobs,
        terminology=terminology,
        tags=tag_repo,
        speakers=speaker_repo,
        chat=PgChatRepo(pool),
        actions=PgPendingActionRepo(pool),
        action_executor=ActionExecutor(speakers=speaker_repo, tags=tag_repo),
        generator=ExtractiveGenerator(),
    )

    app = create_app(settings, resources=res)

    async def _notify(user_id: int, _audio_source_id: int) -> None:
        if search_service is not None:
            search_service.invalidate(user_id=user_id)

    workers: list[Any] = [
        TranscriptionWorker(
            jobs=res.jobs,
            audio_repo=res.audio_repo,
            stt_repo=stt_repo,
            store=store,
            asr=res.asr,
            vad=res.vad,
            on_transcribed=_notify if search_service is not None else None,
        ),
        PurgeWorker(tasks=purge_tasks, store=store, index=index),
        ExportWorker(
            jobs=export_jobs,
            audio_repo=res.audio_repo,
            stt_repo=stt_repo,
            store=store,
            speakers=speaker_repo,
        ),
        ExportExpirySweeper(jobs=export_jobs, store=store),
    ]
    return app, workers, (server, pool)


@asynccontextmanager
async def lifespan() -> Any:
    app, workers, (server, pool) = await build()
    tasks = [asyncio.create_task(w.run_forever(poll_interval=1.0)) for w in workers]
    try:
        yield app
    finally:
        for task in tasks:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        await pool.close()
        server.cleanup()


async def serve() -> None:
    async with lifespan() as app:
        print(f"dev server (PostgreSQL + 本地文件): http://{HOST}:{PORT}  token=dev-token")
        print(f"数据目录: {DEV_DATA}（删掉即清空重来）")
        config = uvicorn.Config(app, host=HOST, port=PORT, log_level="warning")
        await uvicorn.Server(config).serve()


def main() -> int:
    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())

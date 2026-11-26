"""真实 PostgreSQL 的集成测试。

用 pgserver 起一个嵌入式 PostgreSQL 16，跑真实迁移文件。
这验证的是「6 份迁移能否在真库上执行」——在此之前它们只经过语法解析。

无需 Docker：pgserver 自带 PostgreSQL 二进制。
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import asyncpg
import pgserver
import pytest

from qarecorder.repositories import (
    PgAudioSourceRepo,
    PgSttTextRepo,
    PgTranscriptionJobRepo,
    drafts_to_rows,
)
from qarecorder.transcribe import SttDraft

pytestmark = pytest.mark.integration

MIGRATIONS_DIR = Path(__file__).resolve().parents[3] / "infra" / "migrations"


@pytest.fixture(scope="module")
def pg(tmp_path_factory: pytest.TempPathFactory) -> Any:
    data_dir = tmp_path_factory.mktemp("pgdata")
    server = pgserver.get_server(str(data_dir))
    try:
        yield server
    finally:
        server.cleanup()


@pytest.fixture(scope="module")
def migrated(pg: Any) -> Any:
    files = sorted(MIGRATIONS_DIR.glob("*.sql"))
    assert files, f"{MIGRATIONS_DIR} 下没有迁移文件"

    async def _apply() -> None:
        conn = await asyncpg.connect(pg.get_uri())
        try:
            for path in files:
                await conn.execute(path.read_text(encoding="utf-8"))
        finally:
            await conn.close()

    asyncio.run(_apply())
    return pg


@pytest.fixture
async def pool(migrated: Any) -> Any:
    pool = await asyncpg.create_pool(migrated.get_uri(), min_size=1, max_size=2)
    try:
        yield pool
    finally:
        await pool.close()


@pytest.fixture
async def repo(pool: asyncpg.Pool) -> PgAudioSourceRepo:
    return PgAudioSourceRepo(pool)


async def _make_user(pool: asyncpg.Pool, name: str = "tester") -> int:
    async with pool.acquire() as conn:
        return int(
            await conn.fetchval(
                "INSERT INTO app_user (display_name) VALUES ($1) RETURNING id", name
            )
        )


# ------------------------------------------------------------------ 迁移


async def test_all_tables_exist(pool: asyncpg.Pool) -> None:
    expected = {
        "app_user",
        "audio_source",
        "stt_text",
        "speaker_print",
        "speaker_sample",
        "terminology",
        "tag",
        "transcription_job",
        "purge_task",
        "chat_session",
        "chat_message",
        "pending_action",
        "async_job",
    }
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
        )
    assert expected <= {r["tablename"] for r in rows}


async def test_audio_source_columns_added_by_006(pool: asyncpg.Pool) -> None:
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT column_name, is_nullable FROM information_schema.columns
             WHERE table_name = 'audio_source'
            """
        )
    columns = {r["column_name"]: r["is_nullable"] for r in rows}
    assert columns["status"] == "NO"
    assert columns["size_bytes"] == "YES"
    assert columns["sha256"] == "YES"
    # 006 把 path 改成可空：创建时还没有文件
    assert columns["path"] == "YES"


async def test_invalid_status_rejected(pool: asyncpg.Pool) -> None:
    user_id = await _make_user(pool)
    async with pool.acquire() as conn:
        with pytest.raises(asyncpg.CheckViolationError):
            await conn.execute(
                """
                INSERT INTO audio_source
                    (user_id, absolute_start_datetime, absolute_end_datetime, status)
                VALUES ($1, now(), now(), 'bogus')
                """,
                user_id,
            )


async def test_cascade_delete_removes_transcripts(pool: asyncpg.Pool) -> None:
    user_id = await _make_user(pool, "cascade")
    async with pool.acquire() as conn:
        audio_id = await conn.fetchval(
            """
            INSERT INTO audio_source (user_id, absolute_start_datetime, absolute_end_datetime)
            VALUES ($1, now(), now()) RETURNING id
            """,
            user_id,
        )
        text_id = await conn.fetchval(
            """
            INSERT INTO stt_text
                (user_id, audio_source_id, text,
                 absolute_start_datetime, absolute_end_datetime,
                 audio_start_offset, audio_end_offset)
            VALUES ($1, $2, '一句话', now(), now(), 0, 100) RETURNING id
            """,
            user_id,
            audio_id,
        )
        await conn.execute("DELETE FROM audio_source WHERE id = $1", audio_id)
        left = await conn.fetchval("SELECT count(*) FROM stt_text WHERE id = $1", text_id)

    assert left == 0


async def test_replay_key_is_unique(pool: asyncpg.Pool) -> None:
    user_id = await _make_user(pool, "replay")
    async with pool.acquire() as conn:
        audio_id = await conn.fetchval(
            """
            INSERT INTO audio_source (user_id, absolute_start_datetime, absolute_end_datetime)
            VALUES ($1, now(), now()) RETURNING id
            """,
            user_id,
        )
        insert = """
            INSERT INTO stt_text
                (user_id, audio_source_id, text,
                 absolute_start_datetime, absolute_end_datetime,
                 audio_start_offset, audio_end_offset)
            VALUES ($1, $2, '同一句', now(), now(), 500, 900)
        """
        await conn.execute(insert, user_id, audio_id)
        with pytest.raises(asyncpg.UniqueViolationError):
            await conn.execute(insert, user_id, audio_id)


# ------------------------------------------------------------------ 仓储


async def test_pg_async_job_expiry_marks_and_returns(pool: asyncpg.Pool) -> None:
    """过期清理靠一条 UPDATE ... RETURNING：状态先改，再删对象。"""
    from qarecorder.repositories import PgAsyncJobRepo

    user_id = await _make_user(pool, "expiry")
    repo = PgAsyncJobRepo(pool)
    job = await repo.create(user_id=user_id, job_type="export", payload={})

    # 立即过期
    await repo.mark_done(
        job_id=job.id,
        result_path=f"{user_id}/exports/{job.id}.zip",
        size_bytes=10,
        expires_at=datetime.now(UTC) - timedelta(seconds=1),
    )

    expired = await repo.claim_expired(limit=10)
    assert [j.id for j in expired] == [job.id]
    assert expired[0].result_path is not None

    after = await repo.get(user_id=user_id, job_id=job.id)
    assert after is not None and after.status == "expired"
    # 已经处理过的不再返回，否则对象会被反复删
    assert await repo.claim_expired(limit=10) == []


async def test_pg_async_job_progress_is_clamped(pool: asyncpg.Pool) -> None:
    from qarecorder.repositories import PgAsyncJobRepo

    user_id = await _make_user(pool, "progress")
    repo = PgAsyncJobRepo(pool)
    job = await repo.create(user_id=user_id, job_type="export", payload={})

    await repo.set_progress(job_id=job.id, progress=250)
    after = await repo.get(user_id=user_id, job_id=job.id)
    assert after is not None and after.progress == 99


async def test_pg_new_proposal_supersedes_pending_in_session(pool: asyncpg.Pool) -> None:
    """同一会话只留一个待确认：靠事务里的 UPDATE 完成，不依赖应用层顺序。"""
    from qarecorder.repositories import PgChatRepo, PgPendingActionRepo

    user_id = await _make_user(pool, "supersede")
    session = await PgChatRepo(pool).create_session(user_id=user_id, title="t")
    repo = PgPendingActionRepo(pool)
    expires = datetime.now(UTC) + timedelta(minutes=5)

    first = await repo.create(
        user_id=user_id,
        session_id=session.id,
        action_type="rename_speaker",
        payload={"speakerId": 1, "name": "甲"},
        preview="改成甲",
        expires_at=expires,
    )
    second = await repo.create(
        user_id=user_id,
        session_id=session.id,
        action_type="rename_speaker",
        payload={"speakerId": 1, "name": "乙"},
        preview="改成乙",
        expires_at=expires,
    )

    stale = await repo.get(user_id=user_id, action_id=first.id)
    fresh = await repo.get(user_id=user_id, action_id=second.id)
    assert stale is not None and stale.status == "superseded"
    assert fresh is not None and fresh.status == "pending"


async def test_repo_create_and_get(repo: PgAudioSourceRepo, pool: asyncpg.Pool) -> None:
    user_id = await _make_user(pool, "repo")
    start = datetime(2026, 11, 23, 1, 0, tzinfo=UTC)

    created = await repo.create(
        user_id=user_id,
        absolute_start=start,
        absolute_end=start + timedelta(minutes=15),
        metadata={"scenes": [{"offsetMs": 0, "labels": ["speech"]}]},
    )

    assert created.status == "pending"
    assert created.path is None
    assert created.metadata["scenes"][0]["labels"] == ["speech"]

    fetched = await repo.get(user_id=user_id, audio_id=created.id)
    assert fetched is not None
    assert fetched.id == created.id


async def test_repo_get_is_scoped_by_user(repo: PgAudioSourceRepo, pool: asyncpg.Pool) -> None:
    owner = await _make_user(pool, "owner")
    other = await _make_user(pool, "other")
    start = datetime(2026, 11, 23, 2, 0, tzinfo=UTC)

    created = await repo.create(
        user_id=owner, absolute_start=start, absolute_end=start + timedelta(minutes=1), metadata={}
    )

    assert await repo.get(user_id=other, audio_id=created.id) is None


async def test_repo_idempotency_key_lookup(repo: PgAudioSourceRepo, pool: asyncpg.Pool) -> None:
    user_id = await _make_user(pool, "idem")
    start = datetime(2026, 11, 23, 3, 0, tzinfo=UTC)

    first = await repo.create(
        user_id=user_id,
        absolute_start=start,
        absolute_end=start + timedelta(minutes=1),
        metadata={},
        idempotency_key="key-1",
    )
    found = await repo.find_by_idempotency_key(user_id=user_id, key="key-1")

    assert found is not None
    assert found.id == first.id
    assert await repo.find_by_idempotency_key(user_id=user_id, key="missing") is None


async def test_repo_mark_ready_and_failed(repo: PgAudioSourceRepo, pool: asyncpg.Pool) -> None:
    user_id = await _make_user(pool, "state")
    start = datetime(2026, 11, 23, 4, 0, tzinfo=UTC)

    a = await repo.create(
        user_id=user_id, absolute_start=start, absolute_end=start + timedelta(minutes=1), metadata={}
    )
    await repo.mark_ready(audio_id=a.id, path="1/1/audio", size_bytes=8, sha256="a" * 64)
    ready = await repo.get(user_id=user_id, audio_id=a.id)
    assert ready is not None
    assert (ready.status, ready.path, ready.size_bytes, ready.sha256) == (
        "ready",
        "1/1/audio",
        8,
        "a" * 64,
    )

    b = await repo.create(
        user_id=user_id, absolute_start=start, absolute_end=start + timedelta(minutes=1), metadata={}
    )
    await repo.mark_failed(audio_id=b.id)
    failed = await repo.get(user_id=user_id, audio_id=b.id)
    assert failed is not None and failed.status == "failed"


# ------------------------------------------------------- 转写文本仓储


async def _audio_for(pool: asyncpg.Pool, user_id: int) -> int:
    async with pool.acquire() as conn:
        return int(
            await conn.fetchval(
                """
                INSERT INTO audio_source (user_id, absolute_start_datetime, absolute_end_datetime)
                VALUES ($1, $2, $2) RETURNING id
                """,
                user_id,
                datetime(2026, 11, 23, 5, 0, tzinfo=UTC),
            )
        )


async def test_stt_replace_writes_rows_with_absolute_time(pool: asyncpg.Pool) -> None:
    user_id = await _make_user(pool, "stt-write")
    audio_id = await _audio_for(pool, user_id)
    repo = PgSttTextRepo(pool)
    base = datetime(2026, 11, 23, 5, 0, tzinfo=UTC)

    drafts = [
        SttDraft(text="第一句", audio_start_ms=0, audio_end_ms=1000),
        SttDraft(text="第二句", audio_start_ms=2000, audio_end_ms=3200),
    ]
    written = await repo.replace_for_audio(
        user_id=user_id,
        audio_source_id=audio_id,
        rows=drafts_to_rows(drafts, audio_absolute_start=base),
    )

    assert written == 2
    rows = await repo.list_for_audio(user_id=user_id, audio_source_id=audio_id)
    assert [r.text for r in rows] == ["第一句", "第二句"]
    assert rows[0].absolute_start == base
    assert rows[1].absolute_start == base + timedelta(seconds=2)
    assert rows[1].audio_start_offset == 2000
    assert rows[1].audio_end_offset == 3200


async def test_stt_replace_is_full_overwrite(pool: asyncpg.Pool) -> None:
    """整源重算语义：第二次写入必须替换掉第一次的结果，而不是累加。"""
    user_id = await _make_user(pool, "stt-overwrite")
    audio_id = await _audio_for(pool, user_id)
    repo = PgSttTextRepo(pool)
    base = datetime(2026, 11, 23, 6, 0, tzinfo=UTC)

    await repo.replace_for_audio(
        user_id=user_id,
        audio_source_id=audio_id,
        rows=drafts_to_rows(
            [
                SttDraft(text="旧一", audio_start_ms=0, audio_end_ms=100),
                SttDraft(text="旧二", audio_start_ms=200, audio_end_ms=300),
            ],
            audio_absolute_start=base,
        ),
    )
    await repo.replace_for_audio(
        user_id=user_id,
        audio_source_id=audio_id,
        rows=drafts_to_rows(
            [SttDraft(text="新一", audio_start_ms=0, audio_end_ms=100)],
            audio_absolute_start=base,
        ),
    )

    rows = await repo.list_for_audio(user_id=user_id, audio_source_id=audio_id)
    assert [r.text for r in rows] == ["新一"]


async def test_stt_replace_empty_clears_previous(pool: asyncpg.Pool) -> None:
    user_id = await _make_user(pool, "stt-clear")
    audio_id = await _audio_for(pool, user_id)
    repo = PgSttTextRepo(pool)

    await repo.replace_for_audio(
        user_id=user_id,
        audio_source_id=audio_id,
        rows=drafts_to_rows(
            [SttDraft(text="会被清掉", audio_start_ms=0, audio_end_ms=100)],
            audio_absolute_start=datetime(2026, 11, 23, 7, 0, tzinfo=UTC),
        ),
    )
    await repo.replace_for_audio(user_id=user_id, audio_source_id=audio_id, rows=[])

    assert await repo.list_for_audio(user_id=user_id, audio_source_id=audio_id) == []


async def test_stt_rows_scoped_by_user(pool: asyncpg.Pool) -> None:
    owner = await _make_user(pool, "stt-owner")
    other = await _make_user(pool, "stt-other")
    audio_id = await _audio_for(pool, owner)
    repo = PgSttTextRepo(pool)

    await repo.replace_for_audio(
        user_id=owner,
        audio_source_id=audio_id,
        rows=drafts_to_rows(
            [SttDraft(text="属于 owner", audio_start_ms=0, audio_end_ms=100)],
            audio_absolute_start=datetime(2026, 11, 23, 8, 0, tzinfo=UTC),
        ),
    )

    assert await repo.list_for_audio(user_id=other, audio_source_id=audio_id) == []


# ------------------------------------------------------- 任务队列


async def _clear_jobs(pool: asyncpg.Pool) -> None:
    """claim_next 取的是最早的一行，前面用例残留的 pending 会干扰断言。"""
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM transcription_job")


async def test_enqueue_is_idempotent_per_audio(pool: asyncpg.Pool) -> None:
    await _clear_jobs(pool)
    user_id = await _make_user(pool, "queue-enqueue")
    audio_id = await _audio_for(pool, user_id)
    repo = PgTranscriptionJobRepo(pool)

    first = await repo.enqueue(user_id=user_id, audio_source_id=audio_id)
    second = await repo.enqueue(user_id=user_id, audio_source_id=audio_id)

    assert first.id == second.id


async def test_transcription_job_lookup_is_scoped_by_user(pool: asyncpg.Pool) -> None:
    owner = await _make_user(pool, "queue-owner")
    other = await _make_user(pool, "queue-other")
    audio_id = await _audio_for(pool, owner)
    repo = PgTranscriptionJobRepo(pool)
    job = await repo.enqueue(user_id=owner, audio_source_id=audio_id)

    assert await repo.get_for_user(user_id=owner, job_id=job.id) is not None
    assert await repo.get_for_user(user_id=other, job_id=job.id) is None
    assert await repo.get_for_user(user_id=owner, job_id=job.id + 1000000) is None


async def test_owned_claim_recovers_only_abandoned_jobs(pool: asyncpg.Pool) -> None:
    await _clear_jobs(pool)
    user_id = await _make_user(pool, "queue-recovery")
    audio_id = await _audio_for(pool, user_id)
    repo = PgTranscriptionJobRepo(pool)
    job = await repo.enqueue(user_id=user_id, audio_source_id=audio_id)
    async with repo.claim() as first:
        assert first is not None and first.id == job.id
        async with repo.claim() as competing:
            assert competing is None
    async with repo.claim() as recovered:
        assert recovered is not None and recovered.id == job.id
        assert recovered.attempts == 2
        assert "interrupted" in recovered.last_error
        await repo.mark_done(job_id=recovered.id)
    async with repo.claim() as finished:
        assert finished is None


async def test_claim_next_is_exclusive(pool: asyncpg.Pool) -> None:
    """两个 worker 并发取任务时，只有一个能拿到。SKIP LOCKED 的核心保证。"""
    await _clear_jobs(pool)
    user_id = await _make_user(pool, "queue-claim")
    audio_id = await _audio_for(pool, user_id)
    repo = PgTranscriptionJobRepo(pool)
    await repo.enqueue(user_id=user_id, audio_source_id=audio_id)

    a, b = await asyncio.gather(repo.claim_next(), repo.claim_next())

    claimed = [job for job in (a, b) if job is not None]
    assert len(claimed) == 1
    assert claimed[0].status == "running"
    assert claimed[0].attempts == 1


async def test_claim_returns_none_when_empty(pool: asyncpg.Pool) -> None:
    repo = PgTranscriptionJobRepo(pool)
    await _clear_jobs(pool)

    assert await repo.claim_next() is None


async def test_retry_then_fail_after_max_attempts(pool: asyncpg.Pool) -> None:
    await _clear_jobs(pool)
    user_id = await _make_user(pool, "queue-retry")
    audio_id = await _audio_for(pool, user_id)
    repo = PgTranscriptionJobRepo(pool)
    job = await repo.enqueue(user_id=user_id, audio_source_id=audio_id)

    statuses = []
    for _ in range(3):
        claimed = await repo.claim_next()
        assert claimed is not None and claimed.id == job.id
        statuses.append(
            await repo.mark_retry(job_id=job.id, error="boom", max_attempts=3)
        )

    assert statuses == ["pending", "pending", "failed"]
    final = await repo.get(job_id=job.id)
    assert final is not None
    assert final.status == "failed"
    assert final.last_error == "boom"


async def test_mark_done_stops_claiming(pool: asyncpg.Pool) -> None:
    await _clear_jobs(pool)
    user_id = await _make_user(pool, "queue-done")
    audio_id = await _audio_for(pool, user_id)
    repo = PgTranscriptionJobRepo(pool)
    job = await repo.enqueue(user_id=user_id, audio_source_id=audio_id)

    claimed = await repo.claim_next()
    assert claimed is not None
    await repo.mark_done(job_id=job.id)

    done = await repo.get(job_id=job.id)
    assert done is not None and done.status == "done"

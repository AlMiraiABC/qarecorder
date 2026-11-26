"""转写任务队列。

用 PostgreSQL 表当队列：`FOR UPDATE SKIP LOCKED` 让多个 worker 并发取任务时互不阻塞、
也不会拿到同一条。当前量级不需要引入 Redis / RabbitMQ。

状态机：
    pending --claim--> running --ok--> done
                          |
                          +--失败且未达上限--> pending（attempts 已 +1）
                          +--达上限--> failed
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import Protocol

import asyncpg

COLUMNS = """
    id, audio_source_id, user_id, status, attempts, last_error, created_at
"""


@dataclass
class TranscriptionJob:
    id: int
    audio_source_id: int
    user_id: int
    status: str
    attempts: int
    last_error: str | None
    created_at: object


def _row(row: asyncpg.Record) -> TranscriptionJob:
    return TranscriptionJob(
        id=row["id"],
        audio_source_id=row["audio_source_id"],
        user_id=row["user_id"],
        status=row["status"],
        attempts=row["attempts"],
        last_error=row["last_error"],
        created_at=row["created_at"],
    )


class TranscriptionJobRepo(Protocol):
    async def enqueue(self, *, user_id: int, audio_source_id: int) -> TranscriptionJob: ...

    async def claim_next(self) -> TranscriptionJob | None: ...

    def claim(self) -> AbstractAsyncContextManager[TranscriptionJob | None]: ...

    async def mark_done(self, *, job_id: int) -> None: ...

    async def mark_retry(self, *, job_id: int, error: str, max_attempts: int) -> str: ...

    async def get(self, *, job_id: int) -> TranscriptionJob | None: ...

    async def get_for_user(self, *, user_id: int, job_id: int) -> TranscriptionJob | None: ...


class PgTranscriptionJobRepo:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def enqueue(self, *, user_id: int, audio_source_id: int) -> TranscriptionJob:
        """同一音频源重复入队即重置：重转写覆盖旧任务，而不是堆叠。"""
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""
                INSERT INTO transcription_job (audio_source_id, user_id)
                VALUES ($1, $2)
                ON CONFLICT (audio_source_id) DO UPDATE
                   SET status = 'pending',
                       attempts = 0,
                       last_error = NULL,
                       started_at = NULL,
                       finished_at = NULL,
                       updated_at = now()
                RETURNING {COLUMNS}
                """,
                audio_source_id,
                user_id,
            )
        assert row is not None
        return _row(row)

    async def claim_next(self) -> TranscriptionJob | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""
                UPDATE transcription_job
                   SET status = 'running',
                       attempts = attempts + 1,
                       started_at = now(),
                       updated_at = now()
                 WHERE id = (
                     SELECT id FROM transcription_job
                      WHERE status = 'pending'
                      ORDER BY created_at
                      FOR UPDATE SKIP LOCKED
                      LIMIT 1
                 )
                RETURNING {COLUMNS}
                """
            )
        return _row(row) if row else None

    @asynccontextmanager
    async def claim(self) -> AsyncIterator[TranscriptionJob | None]:
        # 会话锁随连接断开释放；活跃 worker 持有锁，崩溃遗留的 running 可重新领取。
        async with self._pool.acquire() as conn:
            candidates = await conn.fetch(
                "SELECT id FROM transcription_job WHERE status IN ('pending', 'running') "
                "ORDER BY created_at"
            )
            for candidate in candidates:
                job_id = candidate["id"]
                locked = await conn.fetchval(
                    "SELECT pg_try_advisory_lock(136323, $1::integer)", job_id
                )
                if not locked:
                    continue
                try:
                    row = await conn.fetchrow(
                        f"""
                        UPDATE transcription_job
                           SET status = 'running', attempts = attempts + 1,
                               started_at = now(), updated_at = now(),
                               last_error = CASE WHEN status = 'running'
                                   THEN 'Previous worker interrupted; retrying' ELSE last_error END
                         WHERE id = $1 AND status IN ('pending', 'running')
                        RETURNING {COLUMNS}
                        """,
                        job_id,
                    )
                    if row is not None:
                        yield _row(row)
                        return
                finally:
                    await conn.execute(
                        "SELECT pg_advisory_unlock(136323, $1::integer)", job_id
                    )
            yield None

    async def mark_done(self, *, job_id: int) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE transcription_job
                   SET status = 'done', finished_at = now(), updated_at = now()
                 WHERE id = $1
                """,
                job_id,
            )

    async def mark_retry(self, *, job_id: int, error: str, max_attempts: int) -> str:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                UPDATE transcription_job
                   SET status = CASE WHEN attempts >= $2 THEN 'failed' ELSE 'pending' END,
                       last_error = $3,
                       finished_at = CASE WHEN attempts >= $2 THEN now() ELSE NULL END,
                       updated_at = now()
                 WHERE id = $1
                RETURNING status
                """,
                job_id,
                max_attempts,
                error[:2000],
            )
        assert row is not None
        return str(row["status"])

    async def get(self, *, job_id: int) -> TranscriptionJob | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"SELECT {COLUMNS} FROM transcription_job WHERE id = $1", job_id
            )
        return _row(row) if row else None

    async def get_for_user(self, *, user_id: int, job_id: int) -> TranscriptionJob | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"SELECT {COLUMNS} FROM transcription_job WHERE id = $1 AND user_id = $2",
                job_id,
                user_id,
            )
        return _row(row) if row else None


class InMemoryTranscriptionJobRepo:
    def __init__(self) -> None:
        self._jobs: dict[int, TranscriptionJob] = {}
        self._by_audio: dict[int, int] = {}
        self._next_id = 1
        self._active: set[int] = set()

    @asynccontextmanager
    async def claim(self) -> AsyncIterator[TranscriptionJob | None]:
        for job in sorted(self._jobs.values(), key=lambda j: j.id):
            if job.status in {"pending", "running"} and job.id not in self._active:
                if job.status == "running":
                    job.last_error = "Previous worker interrupted; retrying"
                self._active.add(job.id)
                job.status = "running"
                job.attempts += 1
                try:
                    yield job
                finally:
                    self._active.remove(job.id)
                return
        yield None

    async def enqueue(self, *, user_id: int, audio_source_id: int) -> TranscriptionJob:
        existing = self._by_audio.get(audio_source_id)
        if existing is not None:
            job = self._jobs[existing]
            job.status = "pending"
            job.attempts = 0
            job.last_error = None
            return job
        job = TranscriptionJob(
            id=self._next_id,
            audio_source_id=audio_source_id,
            user_id=user_id,
            status="pending",
            attempts=0,
            last_error=None,
            created_at=self._next_id,
        )
        self._jobs[job.id] = job
        self._by_audio[audio_source_id] = job.id
        self._next_id += 1
        return job

    async def claim_next(self) -> TranscriptionJob | None:
        for job in sorted(self._jobs.values(), key=lambda j: j.id):
            if job.status == "pending":
                job.status = "running"
                job.attempts += 1
                return job
        return None

    async def mark_done(self, *, job_id: int) -> None:
        self._jobs[job_id].status = "done"

    async def mark_retry(self, *, job_id: int, error: str, max_attempts: int) -> str:
        job = self._jobs[job_id]
        job.last_error = error
        job.status = "failed" if job.attempts >= max_attempts else "pending"
        return job.status

    async def get(self, *, job_id: int) -> TranscriptionJob | None:
        return self._jobs.get(job_id)

    async def get_for_user(self, *, user_id: int, job_id: int) -> TranscriptionJob | None:
        job = self._jobs.get(job_id)
        return job if job is not None and job.user_id == user_id else None

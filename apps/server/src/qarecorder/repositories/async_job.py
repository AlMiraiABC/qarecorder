"""异步任务队列（导出、总结）。

导出可能跨几小时录音、几十兆音频，同步返回会让 HTTP 请求挂住且无法断线重试，
所以做成任务：入队即返回 id，客户端轮询状态，完成后拿产物。

状态机与 transcription_job 一致，`FOR UPDATE SKIP LOCKED` 取任务。
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

import asyncpg

COLUMNS = """
    id, user_id, job_type, payload, status, progress,
    result_path, result_payload, error, size_bytes, expires_at, created_at
"""


@dataclass
class AsyncJob:
    id: str
    user_id: int
    job_type: str
    payload: dict[str, Any]
    status: str
    progress: int
    result_path: str | None = None
    result_payload: dict[str, Any] | None = None
    error: str | None = None
    size_bytes: int | None = None
    expires_at: datetime | None = None
    created_at: object = field(default=None)


def _decode(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        return dict(json.loads(value))
    return dict(value or {})


def _row(row: asyncpg.Record) -> AsyncJob:
    payload = _decode(row["payload"])
    result = row["result_payload"]
    return AsyncJob(
        id=str(row["id"]),
        user_id=row["user_id"],
        job_type=row["job_type"],
        payload=payload,
        status=row["status"],
        progress=row["progress"],
        result_path=row["result_path"],
        result_payload=_decode(result) if result is not None else None,
        error=row["error"],
        size_bytes=row["size_bytes"],
        expires_at=row["expires_at"],
        created_at=row["created_at"],
    )


class AsyncJobRepo(Protocol):
    async def create(
        self, *, user_id: int, job_type: str, payload: dict[str, Any]
    ) -> AsyncJob: ...

    async def get(self, *, user_id: int, job_id: str) -> AsyncJob | None: ...

    async def claim_next(self) -> AsyncJob | None: ...

    async def mark_done(
        self, *, job_id: str, result_path: str, size_bytes: int, expires_at: datetime
    ) -> None: ...

    async def mark_failed(self, *, job_id: str, error: str) -> None: ...

    async def set_progress(self, *, job_id: str, progress: int) -> None: ...

    async def claim_expired(self, *, limit: int = 100) -> list[AsyncJob]:
        """取回已过期但还没清理的产物任务，并标记为 expired。

        先改状态再删对象：删除失败时任务已经不在候选集里，需要人工看日志；
        反过来则可能反复删除同一个 key。
        """
        ...


class PgAsyncJobRepo:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def create(
        self, *, user_id: int, job_type: str, payload: dict[str, Any]
    ) -> AsyncJob:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""
                INSERT INTO async_job (id, user_id, job_type, payload)
                VALUES ($1, $2, $3, $4::jsonb)
                RETURNING {COLUMNS}
                """,
                uuid.uuid4(),
                user_id,
                job_type,
                json.dumps(payload, ensure_ascii=False),
            )
        assert row is not None
        return _row(row)

    async def get(self, *, user_id: int, job_id: str) -> AsyncJob | None:
        try:
            job_uuid = uuid.UUID(job_id)
        except ValueError:
            return None
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"SELECT {COLUMNS} FROM async_job WHERE id = $1 AND user_id = $2",
                job_uuid,
                user_id,
            )
        return _row(row) if row else None

    async def claim_next(self) -> AsyncJob | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""
                UPDATE async_job
                   SET status = 'running', started_at = now()
                 WHERE id = (
                     SELECT id FROM async_job
                      WHERE status = 'pending'
                      ORDER BY created_at
                      FOR UPDATE SKIP LOCKED
                      LIMIT 1
                 )
                RETURNING {COLUMNS}
                """
            )
        return _row(row) if row else None

    async def mark_done(
        self, *, job_id: str, result_path: str, size_bytes: int, expires_at: datetime
    ) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE async_job
                   SET status = 'done', progress = 100, result_path = $2,
                       size_bytes = $3, expires_at = $4, finished_at = now()
                 WHERE id = $1
                """,
                uuid.UUID(job_id),
                result_path,
                size_bytes,
                expires_at,
            )

    async def mark_failed(self, *, job_id: str, error: str) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE async_job
                   SET status = 'failed', error = $2, finished_at = now()
                 WHERE id = $1
                """,
                uuid.UUID(job_id),
                error[:2000],
            )

    async def set_progress(self, *, job_id: str, progress: int) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(
                "UPDATE async_job SET progress = $2 WHERE id = $1",
                uuid.UUID(job_id),
                max(0, min(99, progress)),
            )

    async def claim_expired(self, *, limit: int = 100) -> list[AsyncJob]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"""
                UPDATE async_job
                   SET status = 'expired', finished_at = now()
                 WHERE id IN (
                     SELECT id FROM async_job
                      WHERE status = 'done'
                        AND expires_at IS NOT NULL
                        AND expires_at < now()
                      ORDER BY expires_at
                      FOR UPDATE SKIP LOCKED
                      LIMIT $1
                 )
                RETURNING {COLUMNS}
                """,
                limit,
            )
        return [_row(row) for row in rows]


class InMemoryAsyncJobRepo:
    def __init__(self) -> None:
        self._jobs: dict[str, AsyncJob] = {}

    async def create(
        self, *, user_id: int, job_type: str, payload: dict[str, Any]
    ) -> AsyncJob:
        job = AsyncJob(
            id=str(uuid.uuid4()),
            user_id=user_id,
            job_type=job_type,
            payload=dict(payload),
            status="pending",
            progress=0,
        )
        self._jobs[job.id] = job
        return job

    async def get(self, *, user_id: int, job_id: str) -> AsyncJob | None:
        job = self._jobs.get(job_id)
        if job is None or job.user_id != user_id:
            return None
        return job

    async def claim_next(self) -> AsyncJob | None:
        for job in self._jobs.values():
            if job.status == "pending":
                job.status = "running"
                return job
        return None

    async def mark_done(
        self, *, job_id: str, result_path: str, size_bytes: int, expires_at: datetime
    ) -> None:
        job = self._jobs[job_id]
        job.status = "done"
        job.progress = 100
        job.result_path = result_path
        job.size_bytes = size_bytes
        job.expires_at = expires_at

    async def mark_failed(self, *, job_id: str, error: str) -> None:
        job = self._jobs[job_id]
        job.status = "failed"
        job.error = error

    async def set_progress(self, *, job_id: str, progress: int) -> None:
        self._jobs[job_id].progress = max(0, min(99, progress))

    async def claim_expired(self, *, limit: int = 100) -> list[AsyncJob]:
        now = datetime.now(UTC)
        expired = [
            job
            for job in self._jobs.values()
            if job.status == "done" and job.expires_at is not None and job.expires_at < now
        ][:limit]
        for job in expired:
            job.status = "expired"
        return expired

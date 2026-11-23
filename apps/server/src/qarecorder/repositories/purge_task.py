"""跨库删除任务队列。

真相源是 PostgreSQL：主库删除在一个事务里完成，向量库与图库的清理异步进行，
最终一致。目标行已经从主库消失，所以任务里记的 id 不再有外键约束。

为什么要任务化而不是同步删：向量库与对象存储不参与 PG 事务，任一处失败都会留下
"用户以为删了、其实还留着"的残留。这正是隐私要求里最不能接受的形态。

状态机与 transcription_job 一致：
    pending --claim--> running --ok--> done
                          |
                          +--失败且未达上限--> pending（attempts 已 +1）
                          +--达上限--> failed
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import asyncpg

COLUMNS = "id, user_id, target_type, target_id, status, attempts, last_error, created_at"

PURGEABLE_TYPES = ("audio_source", "stt_text", "speaker")


@dataclass
class PurgeTask:
    id: int
    user_id: int
    target_type: str
    target_id: int
    status: str
    attempts: int
    last_error: str | None


def _row(row: asyncpg.Record) -> PurgeTask:
    return PurgeTask(
        id=row["id"],
        user_id=row["user_id"],
        target_type=row["target_type"],
        target_id=row["target_id"],
        status=row["status"],
        attempts=row["attempts"],
        last_error=row["last_error"],
    )


class PurgeTaskRepo(Protocol):
    async def enqueue(self, *, user_id: int, targets: list[tuple[str, int]]) -> int:
        """返回实际新建的任务数。同一目标已有待办时不重复插入。"""
        ...

    async def claim_next(self) -> PurgeTask | None: ...

    async def mark_done(self, *, task_id: int) -> None: ...

    async def mark_retry(self, *, task_id: int, error: str, max_attempts: int) -> str: ...

    async def list_tasks(self, *, user_id: int, status: str | None = None) -> list[PurgeTask]: ...


class PgPurgeTaskRepo:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def enqueue(self, *, user_id: int, targets: list[tuple[str, int]]) -> int:
        if not targets:
            return 0
        for target_type, _ in targets:
            if target_type not in PURGEABLE_TYPES:
                raise ValueError(f"未知的清理目标类型：{target_type}")

        types = [t for t, _ in targets]
        ids = [i for _, i in targets]
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                WITH input AS (
                    SELECT unnest($2::text[]) AS target_type,
                           unnest($3::bigint[]) AS target_id
                ), inserted AS (
                    INSERT INTO purge_task (user_id, target_type, target_id)
                    SELECT $1, target_type, target_id FROM input
                    ON CONFLICT (target_type, target_id) DO NOTHING
                    RETURNING 1
                )
                SELECT count(*) AS n FROM inserted
                """,
                user_id,
                types,
                ids,
            )
        return int(row["n"]) if row else 0

    async def claim_next(self) -> PurgeTask | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""
                UPDATE purge_task
                   SET status = 'running',
                       attempts = attempts + 1,
                       updated_at = now()
                 WHERE id = (
                     SELECT id FROM purge_task
                      WHERE status = 'pending'
                      ORDER BY created_at
                      FOR UPDATE SKIP LOCKED
                      LIMIT 1
                 )
                RETURNING {COLUMNS}
                """
            )
        return _row(row) if row else None

    async def mark_done(self, *, task_id: int) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(
                "UPDATE purge_task SET status = 'done', updated_at = now() WHERE id = $1",
                task_id,
            )

    async def mark_retry(self, *, task_id: int, error: str, max_attempts: int) -> str:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                UPDATE purge_task
                   SET status = CASE WHEN attempts >= $2 THEN 'failed' ELSE 'pending' END,
                       last_error = $3,
                       updated_at = now()
                 WHERE id = $1
                RETURNING status
                """,
                task_id,
                max_attempts,
                error[:2000],
            )
        assert row is not None
        return str(row["status"])

    async def list_tasks(self, *, user_id: int, status: str | None = None) -> list[PurgeTask]:
        args: list[object] = [user_id]
        where = ["user_id = $1"]
        if status is not None:
            args.append(status)
            where.append(f"status = ${len(args)}")
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"SELECT {COLUMNS} FROM purge_task WHERE {' AND '.join(where)} ORDER BY id",
                *args,
            )
        return [_row(r) for r in rows]


class InMemoryPurgeTaskRepo:
    def __init__(self) -> None:
        self._tasks: dict[int, PurgeTask] = {}
        self._keys: dict[tuple[str, int], int] = {}
        self._next_id = 1

    async def enqueue(self, *, user_id: int, targets: list[tuple[str, int]]) -> int:
        created = 0
        for target_type, target_id in targets:
            if target_type not in PURGEABLE_TYPES:
                raise ValueError(f"未知的清理目标类型：{target_type}")
            if (target_type, target_id) in self._keys:
                continue
            task = PurgeTask(
                id=self._next_id,
                user_id=user_id,
                target_type=target_type,
                target_id=target_id,
                status="pending",
                attempts=0,
                last_error=None,
            )
            self._tasks[task.id] = task
            self._keys[(target_type, target_id)] = task.id
            self._next_id += 1
            created += 1
        return created

    async def claim_next(self) -> PurgeTask | None:
        for task in sorted(self._tasks.values(), key=lambda t: t.id):
            if task.status == "pending":
                task.status = "running"
                task.attempts += 1
                return task
        return None

    async def mark_done(self, *, task_id: int) -> None:
        self._tasks[task_id].status = "done"

    async def mark_retry(self, *, task_id: int, error: str, max_attempts: int) -> str:
        task = self._tasks[task_id]
        task.last_error = error
        task.status = "failed" if task.attempts >= max_attempts else "pending"
        return task.status

    async def list_tasks(self, *, user_id: int, status: str | None = None) -> list[PurgeTask]:
        return [
            t
            for t in self._tasks.values()
            if t.user_id == user_id and (status is None or t.status == status)
        ]

"""音频源仓储。

路由层只依赖 AudioSourceRepo 协议，测试用内存实现，生产用 PostgreSQL。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

import asyncpg

COLUMNS = """
    id, user_id, path, metadata,
    absolute_start_datetime, absolute_end_datetime,
    status, size_bytes, sha256, created_at
"""


@dataclass
class AudioSource:
    id: int
    user_id: int
    path: str | None
    metadata: dict[str, Any]
    absolute_start_datetime: datetime
    absolute_end_datetime: datetime
    status: str
    size_bytes: int | None
    sha256: str | None
    created_at: datetime


def _row_to_audio(row: Sequence[Any]) -> AudioSource:
    import json

    metadata = row[3]
    if isinstance(metadata, str):
        metadata = json.loads(metadata)
    return AudioSource(
        id=row[0],
        user_id=row[1],
        path=row[2],
        metadata=metadata or {},
        absolute_start_datetime=row[4],
        absolute_end_datetime=row[5],
        status=row[6],
        size_bytes=row[7],
        sha256=row[8],
        created_at=row[9],
    )


class AudioSourceRepo(Protocol):
    async def create(
        self,
        *,
        user_id: int,
        absolute_start: datetime,
        absolute_end: datetime,
        metadata: dict[str, Any],
        idempotency_key: str | None = None,
    ) -> AudioSource: ...

    async def get(self, *, user_id: int, audio_id: int) -> AudioSource | None: ...

    async def list(
        self,
        *,
        user_id: int,
        from_: datetime | None = None,
        to: datetime | None = None,
        cursor: int | None = None,
        limit: int = 50,
    ) -> tuple[list[AudioSource], int | None]:
        """按起始时间升序返回，游标为上一页最后一条 id。"""
        ...

    async def find_by_idempotency_key(
        self, *, user_id: int, key: str
    ) -> AudioSource | None: ...

    async def mark_ready(
        self, *, audio_id: int, path: str, size_bytes: int, sha256: str
    ) -> None: ...

    async def mark_failed(self, *, audio_id: int) -> None: ...

    async def select_by_range(
        self,
        *,
        user_id: int,
        from_: datetime | None = None,
        to: datetime | None = None,
        audio_ids: Sequence[int] | None = None,
    ) -> Sequence[AudioSource]:
        """按条件筛选音频源。条件为空即全量——「要不要允许空条件」是调用方的业务判断，
        不在仓储里做，否则删除与导出就得分叉两份实现。"""
        ...

    async def delete_many(self, *, user_id: int, audio_ids: Sequence[int]) -> int: ...


class PgAudioSourceRepo:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def create(
        self,
        *,
        user_id: int,
        absolute_start: datetime,
        absolute_end: datetime,
        metadata: dict[str, Any],
        idempotency_key: str | None = None,
    ) -> AudioSource:
        import json

        meta = dict(metadata)
        if idempotency_key:
            meta["idempotencyKey"] = idempotency_key

        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""
                INSERT INTO audio_source
                    (user_id, metadata, absolute_start_datetime, absolute_end_datetime)
                VALUES ($1, $2::jsonb, $3, $4)
                RETURNING {COLUMNS}
                """,
                user_id,
                json.dumps(meta, ensure_ascii=False),
                absolute_start,
                absolute_end,
            )
        assert row is not None
        return _row_to_audio(tuple(row))

    async def get(self, *, user_id: int, audio_id: int) -> AudioSource | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"SELECT {COLUMNS} FROM audio_source WHERE id = $1 AND user_id = $2",
                audio_id,
                user_id,
            )
        return _row_to_audio(tuple(row)) if row else None

    async def list(
        self,
        *,
        user_id: int,
        from_: datetime | None = None,
        to: datetime | None = None,
        cursor: int | None = None,
        limit: int = 50,
    ) -> tuple[list[AudioSource], int | None]:
        args: list[object] = [user_id]
        where = ["user_id = $1"]

        if from_ is not None:
            args.append(from_)
            where.append(f"absolute_start_datetime >= ${len(args)}")
        if to is not None:
            args.append(to)
            where.append(f"absolute_start_datetime < ${len(args)}")
        if cursor is not None:
            args.append(cursor)
            where.append(
                f"(absolute_start_datetime, id) > "
                f"(SELECT absolute_start_datetime, id FROM audio_source "
                f"WHERE id = ${len(args)} AND user_id = $1)"
            )

        args.append(limit + 1)
        sql = f"""
            SELECT {COLUMNS}
              FROM audio_source
             WHERE {' AND '.join(where)}
             ORDER BY absolute_start_datetime, id
             LIMIT ${len(args)}
        """

        async with self._pool.acquire() as conn:
            records = await conn.fetch(sql, *args)

        has_more = len(records) > limit
        items = [_row_to_audio(tuple(r)) for r in records[:limit]]
        next_cursor = items[-1].id if has_more and items else None
        return items, next_cursor

    async def find_by_idempotency_key(
        self, *, user_id: int, key: str
    ) -> AudioSource | None:
        # 数据量按用户维度很小，先不加表达式索引
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""
                SELECT {COLUMNS} FROM audio_source
                 WHERE user_id = $1 AND metadata->>'idempotencyKey' = $2
                 ORDER BY id DESC LIMIT 1
                """,
                user_id,
                key,
            )
        return _row_to_audio(tuple(row)) if row else None

    async def mark_ready(
        self, *, audio_id: int, path: str, size_bytes: int, sha256: str
    ) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE audio_source
                   SET status = 'ready', path = $2, size_bytes = $3, sha256 = $4
                 WHERE id = $1
                """,
                audio_id,
                path,
                size_bytes,
                sha256,
            )

    async def mark_failed(self, *, audio_id: int) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(
                "UPDATE audio_source SET status = 'failed' WHERE id = $1", audio_id
            )

    async def select_by_range(
        self,
        *,
        user_id: int,
        from_: datetime | None = None,
        to: datetime | None = None,
        audio_ids: Sequence[int] | None = None,
    ) -> Sequence[AudioSource]:
        args: list[object] = [user_id]
        where = ["user_id = $1"]
        if from_ is not None:
            args.append(from_)
            where.append(f"absolute_start_datetime >= ${len(args)}")
        if to is not None:
            args.append(to)
            where.append(f"absolute_start_datetime < ${len(args)}")
        if audio_ids:
            args.append(audio_ids)
            where.append(f"id = ANY(${len(args)}::bigint[])")

        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"SELECT {COLUMNS} FROM audio_source WHERE {' AND '.join(where)} ORDER BY id",
                *args,
            )
        return [_row_to_audio(tuple(r)) for r in rows]

    async def delete_many(self, *, user_id: int, audio_ids: Sequence[int]) -> int:
        if not audio_ids:
            return 0
        async with self._pool.acquire() as conn:
            status = await conn.execute(
                "DELETE FROM audio_source WHERE user_id = $1 AND id = ANY($2::bigint[])",
                user_id,
                list(audio_ids),
            )
        # asyncpg 返回 "DELETE n"
        return int(status.split()[-1])


class InMemoryAudioSourceRepo:
    def __init__(self) -> None:
        self._rows: dict[int, AudioSource] = {}
        self._next_id = 1

    async def create(
        self,
        *,
        user_id: int,
        absolute_start: datetime,
        absolute_end: datetime,
        metadata: dict[str, Any],
        idempotency_key: str | None = None,
    ) -> AudioSource:
        meta = dict(metadata)
        if idempotency_key:
            meta["idempotencyKey"] = idempotency_key
        row = AudioSource(
            id=self._next_id,
            user_id=user_id,
            path=None,
            metadata=meta,
            absolute_start_datetime=absolute_start,
            absolute_end_datetime=absolute_end,
            status="pending",
            size_bytes=None,
            sha256=None,
            created_at=absolute_start,
        )
        self._rows[row.id] = row
        self._next_id += 1
        return row

    async def get(self, *, user_id: int, audio_id: int) -> AudioSource | None:
        row = self._rows.get(audio_id)
        if row is None or row.user_id != user_id:
            return None
        return row

    async def find_by_idempotency_key(
        self, *, user_id: int, key: str
    ) -> AudioSource | None:
        for row in reversed(list(self._rows.values())):
            if row.user_id == user_id and row.metadata.get("idempotencyKey") == key:
                return row
        return None

    async def list(
        self,
        *,
        user_id: int,
        from_: datetime | None = None,
        to: datetime | None = None,
        cursor: int | None = None,
        limit: int = 50,
    ) -> tuple[list[AudioSource], int | None]:
        rows = [r for r in self._rows.values() if r.user_id == user_id]
        if from_ is not None:
            rows = [r for r in rows if r.absolute_start_datetime >= from_]
        if to is not None:
            rows = [r for r in rows if r.absolute_start_datetime < to]
        rows.sort(key=lambda r: (r.absolute_start_datetime, r.id))

        if cursor is not None:
            seen = [i for i, r in enumerate(rows) if r.id == cursor]
            rows = rows[seen[0] + 1 :] if seen else rows

        page = rows[:limit]
        next_cursor = page[-1].id if len(rows) > limit and page else None
        return page, next_cursor

    async def mark_ready(
        self, *, audio_id: int, path: str, size_bytes: int, sha256: str
    ) -> None:
        row = self._rows[audio_id]
        row.path = path
        row.size_bytes = size_bytes
        row.sha256 = sha256
        row.status = "ready"

    async def mark_failed(self, *, audio_id: int) -> None:
        self._rows[audio_id].status = "failed"

    async def select_by_range(
        self,
        *,
        user_id: int,
        from_: datetime | None = None,
        to: datetime | None = None,
        audio_ids: Sequence[int] | None = None,
    ) -> Sequence[AudioSource]:
        wanted: set[int] | None = set(audio_ids) if audio_ids else None
        selected = [
            row
            for row in self._rows.values()
            if row.user_id == user_id
            and (wanted is None or row.id in wanted)
            and (from_ is None or row.absolute_start_datetime >= from_)
            and (to is None or row.absolute_start_datetime < to)
        ]
        return sorted(selected, key=lambda r: r.id)

    async def delete_many(self, *, user_id: int, audio_ids: Sequence[int]) -> int:
        removed = 0
        for audio_id in audio_ids:
            row = self._rows.get(audio_id)
            if row is not None and row.user_id == user_id:
                del self._rows[audio_id]
                removed += 1
        return removed

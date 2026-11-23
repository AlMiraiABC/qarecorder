"""时间点标签。

标签挂在「音频源 + 毫秒偏移」上，但**归属靠时间落在哪条转写里决定**：一个标签标的是
「这个时刻发生了这件事」，所以按标签过滤转写时要定位到那句话，而不是带出整段录音。

标签可能落在静音段（无人认领）。这时退一步给「时间上最近的那条转写」，
既不会空手而归，也不会一次吐出整段录音的几十条。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

import asyncpg

COLUMNS = "id, user_id, name, description, absolute_datetime, audio_source_id, audio_offset"


@dataclass
class Tag:
    id: int
    user_id: int
    name: str
    description: str | None
    absolute_datetime: datetime
    audio_source_id: int | None
    audio_offset: int | None


def _row(row: asyncpg.Record) -> Tag:
    return Tag(
        id=row["id"],
        user_id=row["user_id"],
        name=row["name"],
        description=row["description"],
        absolute_datetime=row["absolute_datetime"],
        audio_source_id=row["audio_source_id"],
        audio_offset=row["audio_offset"],
    )


class TagRepo(Protocol):
    async def create(
        self,
        *,
        user_id: int,
        name: str,
        absolute_datetime: datetime,
        description: str | None = None,
        audio_source_id: int | None = None,
        audio_offset: int | None = None,
    ) -> Tag: ...

    async def list(self, *, user_id: int) -> list[Tag]: ...

    async def get(self, *, user_id: int, tag_id: int) -> Tag | None: ...

    async def update(
        self,
        *,
        user_id: int,
        tag_id: int,
        name: str | None = None,
        description: str | None = None,
        absolute_datetime: datetime | None = None,
        audio_source_id: int | None = None,
        audio_offset: int | None = None,
    ) -> Tag | None: ...

    async def delete(self, *, user_id: int, tag_id: int) -> bool: ...


class PgTagRepo:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def create(
        self,
        *,
        user_id: int,
        name: str,
        absolute_datetime: datetime,
        description: str | None = None,
        audio_source_id: int | None = None,
        audio_offset: int | None = None,
    ) -> Tag:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""
                INSERT INTO tag
                    (user_id, name, description, absolute_datetime, audio_source_id, audio_offset)
                VALUES ($1, $2, $3, $4, $5, $6)
                RETURNING {COLUMNS}
                """,
                user_id,
                name,
                description,
                absolute_datetime,
                audio_source_id,
                audio_offset,
            )
        assert row is not None
        return _row(row)

    async def list(self, *, user_id: int) -> list[Tag]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"SELECT {COLUMNS} FROM tag WHERE user_id = $1 ORDER BY absolute_datetime, id",
                user_id,
            )
        return [_row(r) for r in rows]

    async def get(self, *, user_id: int, tag_id: int) -> Tag | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"SELECT {COLUMNS} FROM tag WHERE id = $1 AND user_id = $2", tag_id, user_id
            )
        return _row(row) if row else None

    async def update(
        self,
        *,
        user_id: int,
        tag_id: int,
        name: str | None = None,
        description: str | None = None,
        absolute_datetime: datetime | None = None,
        audio_source_id: int | None = None,
        audio_offset: int | None = None,
    ) -> Tag | None:
        args: list[object] = [tag_id, user_id]
        sets: list[str] = []
        for column, value in (
            ("name", name),
            ("description", description),
            ("absolute_datetime", absolute_datetime),
            ("audio_source_id", audio_source_id),
            ("audio_offset", audio_offset),
        ):
            if value is not None:
                args.append(value)
                sets.append(f"{column} = ${len(args)}")
        if not sets:
            return await self.get(user_id=user_id, tag_id=tag_id)

        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""
                UPDATE tag SET {", ".join(sets)} WHERE id = $1 AND user_id = $2
                RETURNING {COLUMNS}
                """,
                *args,
            )
        return _row(row) if row else None

    async def delete(self, *, user_id: int, tag_id: int) -> bool:
        async with self._pool.acquire() as conn:
            status = await conn.execute(
                "DELETE FROM tag WHERE id = $1 AND user_id = $2", tag_id, user_id
            )
        return bool(status.endswith(" 1"))


class InMemoryTagRepo:
    def __init__(self) -> None:
        self._items: dict[int, Tag] = {}
        self._next_id = 1

    async def create(
        self,
        *,
        user_id: int,
        name: str,
        absolute_datetime: datetime,
        description: str | None = None,
        audio_source_id: int | None = None,
        audio_offset: int | None = None,
    ) -> Tag:
        tag = Tag(
            id=self._next_id,
            user_id=user_id,
            name=name,
            description=description,
            absolute_datetime=absolute_datetime,
            audio_source_id=audio_source_id,
            audio_offset=audio_offset,
        )
        self._items[tag.id] = tag
        self._next_id += 1
        return tag

    async def list(self, *, user_id: int) -> list[Tag]:
        return sorted(
            (t for t in self._items.values() if t.user_id == user_id),
            key=lambda t: (t.absolute_datetime, t.id),
        )

    async def get(self, *, user_id: int, tag_id: int) -> Tag | None:
        tag = self._items.get(tag_id)
        return tag if tag and tag.user_id == user_id else None

    async def update(
        self,
        *,
        user_id: int,
        tag_id: int,
        name: str | None = None,
        description: str | None = None,
        absolute_datetime: datetime | None = None,
        audio_source_id: int | None = None,
        audio_offset: int | None = None,
    ) -> Tag | None:
        tag = await self.get(user_id=user_id, tag_id=tag_id)
        if tag is None:
            return None
        if name is not None:
            tag.name = name
        if description is not None:
            tag.description = description
        if absolute_datetime is not None:
            tag.absolute_datetime = absolute_datetime
        if audio_source_id is not None:
            tag.audio_source_id = audio_source_id
        if audio_offset is not None:
            tag.audio_offset = audio_offset
        return tag

    async def delete(self, *, user_id: int, tag_id: int) -> bool:
        tag = self._items.get(tag_id)
        if tag is None or tag.user_id != user_id:
            return False
        del self._items[tag_id]
        return True

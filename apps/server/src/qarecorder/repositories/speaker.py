"""说话人与声纹样本。

M2 声纹还没做，所以这里没有「聚类出说话人」的能力——但**用户管理**必须先有：
聚类一定会把同一个人拆成两个，合并是唯一的补救手段，而重命名是把占位条目转正的唯一路径。

合并语义（已确认）：源说话人被删除，其转写与声纹样本全部转到目标名下，**不提供撤销**。
要撤销只能再合并回去，而那时「原本是两个人」这个信息已经丢了。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import asyncpg

from .stt_text import InMemorySttTextRepo

COLUMNS = "id, user_id, name, voiceprint_ref, is_placeholder, updated_at"


@dataclass
class Speaker:
    id: int
    user_id: int
    name: str
    voiceprint_ref: str | None
    is_placeholder: bool
    updated_at: object


def _row(row: asyncpg.Record) -> Speaker:
    return Speaker(
        id=row["id"],
        user_id=row["user_id"],
        name=row["name"],
        voiceprint_ref=row["voiceprint_ref"],
        is_placeholder=row["is_placeholder"],
        updated_at=row["updated_at"],
    )


class SpeakerRepo(Protocol):
    async def create(
        self, *, user_id: int, name: str, voiceprint_ref: str | None, is_placeholder: bool
    ) -> Speaker: ...

    async def list(
        self, *, user_id: int, placeholder_only: bool = False
    ) -> Sequence[Speaker]: ...

    async def get(self, *, user_id: int, speaker_id: int) -> Speaker | None: ...

    async def rename(self, *, user_id: int, speaker_id: int, name: str) -> Speaker | None:
        """改名同时把占位标记清掉：用户给它起了名字，它就不再是占位条目。"""
        ...

    async def delete(self, *, user_id: int, speaker_id: int) -> bool: ...

    async def merge(self, *, user_id: int, target_id: int, source_id: int) -> int:
        """把 source 合并进 target，返回迁移的转写条数。"""
        ...

    async def sample_ids(self, *, user_id: int, speaker_id: int) -> Sequence[int]: ...

    async def add_sample(self, *, user_id: int, speaker_id: int, stt_text_id: int) -> bool:
        """返回是否新增（重复添加返回 False）。"""
        ...


class PgSpeakerRepo:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def create(
        self, *, user_id: int, name: str, voiceprint_ref: str | None, is_placeholder: bool
    ) -> Speaker:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""
                INSERT INTO speaker_print (user_id, name, voiceprint_ref, is_placeholder)
                VALUES ($1, $2, $3, $4)
                RETURNING {COLUMNS}
                """,
                user_id,
                name,
                voiceprint_ref,
                is_placeholder,
            )
        assert row is not None
        return _row(row)

    async def list(
        self, *, user_id: int, placeholder_only: bool = False
    ) -> Sequence[Speaker]:
        where = "user_id = $1"
        if placeholder_only:
            where += " AND is_placeholder"
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"SELECT {COLUMNS} FROM speaker_print WHERE {where} ORDER BY id", user_id
            )
        return [_row(r) for r in rows]

    async def get(self, *, user_id: int, speaker_id: int) -> Speaker | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"SELECT {COLUMNS} FROM speaker_print WHERE id = $1 AND user_id = $2",
                speaker_id,
                user_id,
            )
        return _row(row) if row else None

    async def rename(self, *, user_id: int, speaker_id: int, name: str) -> Speaker | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""
                UPDATE speaker_print
                   SET name = $3, is_placeholder = false, updated_at = now()
                 WHERE id = $1 AND user_id = $2
                RETURNING {COLUMNS}
                """,
                speaker_id,
                user_id,
                name,
            )
        return _row(row) if row else None

    async def delete(self, *, user_id: int, speaker_id: int) -> bool:
        async with self._pool.acquire() as conn:
            status = await conn.execute(
                "DELETE FROM speaker_print WHERE id = $1 AND user_id = $2", speaker_id, user_id
            )
        return bool(status.endswith(" 1"))

    async def merge(self, *, user_id: int, target_id: int, source_id: int) -> int:
        if target_id == source_id:
            raise ValueError("不能把说话人合并到自己")

        async with self._pool.acquire() as conn, conn.transaction():
            owned = await conn.fetch(
                "SELECT id FROM speaker_print WHERE user_id = $1 AND id = ANY($2::bigint[])",
                user_id,
                [target_id, source_id],
            )
            if len(owned) != 2:
                raise LookupError("说话人不存在")

            # 样本先搬：speaker_sample 的主键是 (speaker_id, stt_text_id)，
            # 两边共有同一条样本时会撞键，跳过即可
            await conn.execute(
                """
                INSERT INTO speaker_sample (speaker_id, stt_text_id)
                SELECT $1, stt_text_id FROM speaker_sample WHERE speaker_id = $2
                ON CONFLICT DO NOTHING
                """,
                target_id,
                source_id,
            )
            moved = await conn.execute(
                "UPDATE stt_text SET speaker_id = $1 WHERE user_id = $2 AND speaker_id = $3",
                target_id,
                user_id,
                source_id,
            )
            await conn.execute("DELETE FROM speaker_print WHERE id = $1", source_id)

        return int(moved.split()[-1])

    async def sample_ids(self, *, user_id: int, speaker_id: int) -> Sequence[int]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT s.stt_text_id
                  FROM speaker_sample s
                  JOIN speaker_print p ON p.id = s.speaker_id
                 WHERE p.user_id = $1 AND s.speaker_id = $2
                 ORDER BY s.stt_text_id
                """,
                user_id,
                speaker_id,
            )
        return [int(r["stt_text_id"]) for r in rows]

    async def add_sample(self, *, user_id: int, speaker_id: int, stt_text_id: int) -> bool:
        async with self._pool.acquire() as conn:
            status = await conn.execute(
                """
                INSERT INTO speaker_sample (speaker_id, stt_text_id)
                SELECT p.id, s.id
                  FROM speaker_print p, stt_text s
                 WHERE p.id = $1 AND p.user_id = $2
                   AND s.id = $3 AND s.user_id = $2
                ON CONFLICT DO NOTHING
                """,
                speaker_id,
                user_id,
                stt_text_id,
            )
        return bool(status.endswith(" 1"))


class InMemorySpeakerRepo:
    def __init__(self, stt_repo: InMemorySttTextRepo | None = None) -> None:
        self._items: dict[int, Speaker] = {}
        self._samples: set[tuple[int, int]] = set()
        self._next_id = 1
        # PG 版在 merge 的事务里跨表更新 stt_text；内存版没有事务，
        # 通过这个引用完成同样的归属迁移
        self._stt = stt_repo

    async def create(
        self, *, user_id: int, name: str, voiceprint_ref: str | None, is_placeholder: bool
    ) -> Speaker:
        speaker = Speaker(
            id=self._next_id,
            user_id=user_id,
            name=name,
            voiceprint_ref=voiceprint_ref,
            is_placeholder=is_placeholder,
            updated_at=None,
        )
        self._items[speaker.id] = speaker
        self._next_id += 1
        return speaker

    async def list(
        self, *, user_id: int, placeholder_only: bool = False
    ) -> Sequence[Speaker]:
        return [
            s
            for s in sorted(self._items.values(), key=lambda s: s.id)
            if s.user_id == user_id and (not placeholder_only or s.is_placeholder)
        ]

    async def get(self, *, user_id: int, speaker_id: int) -> Speaker | None:
        speaker = self._items.get(speaker_id)
        return speaker if speaker and speaker.user_id == user_id else None

    async def rename(self, *, user_id: int, speaker_id: int, name: str) -> Speaker | None:
        speaker = await self.get(user_id=user_id, speaker_id=speaker_id)
        if speaker is None:
            return None
        speaker.name = name
        speaker.is_placeholder = False
        return speaker

    async def delete(self, *, user_id: int, speaker_id: int) -> bool:
        speaker = await self.get(user_id=user_id, speaker_id=speaker_id)
        if speaker is None:
            return False
        if self._stt is not None:
            await self._stt.assign_speaker(
                user_id=user_id, from_speaker_id=speaker_id, to_speaker_id=None
            )
        del self._items[speaker_id]
        self._samples = {s for s in self._samples if s[0] != speaker_id}
        return True

    async def merge(self, *, user_id: int, target_id: int, source_id: int) -> int:
        if target_id == source_id:
            raise ValueError("不能把说话人合并到自己")
        target = await self.get(user_id=user_id, speaker_id=target_id)
        source = await self.get(user_id=user_id, speaker_id=source_id)
        if target is None or source is None:
            raise LookupError("说话人不存在")

        for _, stt_id in [s for s in self._samples if s[0] == source_id]:
            self._samples.add((target_id, stt_id))
        self._samples = {s for s in self._samples if s[0] != source_id}

        moved = 0
        if self._stt is not None:
            moved = await self._stt.assign_speaker(
                user_id=user_id, from_speaker_id=source_id, to_speaker_id=target_id
            )
        del self._items[source_id]
        return moved

    async def sample_ids(self, *, user_id: int, speaker_id: int) -> Sequence[int]:
        speaker = await self.get(user_id=user_id, speaker_id=speaker_id)
        if speaker is None:
            return []
        return sorted(stt_id for sid, stt_id in self._samples if sid == speaker_id)

    async def add_sample(self, *, user_id: int, speaker_id: int, stt_text_id: int) -> bool:
        speaker = await self.get(user_id=user_id, speaker_id=speaker_id)
        if speaker is None:
            return False
        key = (speaker_id, stt_text_id)
        if key in self._samples:
            return False
        self._samples.add(key)
        return True

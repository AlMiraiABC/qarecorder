"""转写文本仓储。

转写采用「整源重算」语义：替换某音频源的全部结果，而不是增量追加。
原因见 docs/plan/M1.md —— 模型输出非确定，按起点判重的增量策略必然漏判。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Protocol

import asyncpg

from qarecorder.transcribe import SttDraft


@dataclass(frozen=True)
class SttTextRow:
    text: str
    absolute_start: datetime
    absolute_end: datetime
    audio_start_offset: int
    audio_end_offset: int
    speaker_label: str | None = None


def drafts_to_rows(drafts: list[SttDraft], *, audio_absolute_start: datetime) -> list[SttTextRow]:
    """把相对偏移换算成绝对时间。偏移单位统一为毫秒。"""
    rows: list[SttTextRow] = []
    for draft in drafts:
        rows.append(
            SttTextRow(
                text=draft.text,
                absolute_start=audio_absolute_start + timedelta(milliseconds=draft.audio_start_ms),
                absolute_end=audio_absolute_start + timedelta(milliseconds=draft.audio_end_ms),
                audio_start_offset=draft.audio_start_ms,
                audio_end_offset=draft.audio_end_ms,
                speaker_label=draft.speaker_label,
            )
        )
    return rows


def _escape_like(value: str) -> str:
    """ILIKE 的通配符要转义，否则用户搜「50%」会变成匹配任意内容。"""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _row_to_item(row: asyncpg.Record) -> TranscriptItem:
    return TranscriptItem(
        id=row["id"],
        audio_source_id=row["audio_source_id"],
        text=row["text"],
        absolute_start=row["absolute_start_datetime"],
        absolute_end=row["absolute_end_datetime"],
        audio_start_offset=row["audio_start_offset"],
        audio_end_offset=row["audio_end_offset"],
        speaker_id=row["speaker_id"],
        speaker_label=row["speaker_label"],
    )


class SttTextRepo(Protocol):
    async def replace_for_audio(
        self, *, user_id: int, audio_source_id: int, rows: list[SttTextRow]
    ) -> int: ...

    async def list_for_audio(self, *, user_id: int, audio_source_id: int) -> list[SttTextRow]: ...

    async def get_item(self, *, user_id: int, stt_id: int) -> TranscriptItem | None: ...

    async def list_by_ids(
        self, *, user_id: int, stt_ids: list[int]
    ) -> list[TranscriptItem]:
        """按 id 批量取，用于检索命中后回表拿最新文本。顺序不保证。"""
        ...

    async def list_ids_for_audio(
        self, *, user_id: int, audio_source_ids: list[int]
    ) -> list[int]:
        """删除前先取走 stt_id：主库删掉后就再也查不到这些 id，向量清理会漏。"""
        ...

    async def search_text(
        self, *, user_id: int, keywords: list[str], limit: int
    ) -> list[TranscriptItem]:
        """按关键词字面匹配。用于术语精确召回：向量模型对罕见专名表征很弱。"""
        ...

    async def find_covering(
        self, *, user_id: int, at: datetime, audio_source_id: int | None = None
    ) -> TranscriptItem | None:
        """找出时间区间包含 `at` 的那条转写。标签定位到句子的依据。"""
        ...

    async def find_nearest(
        self, *, user_id: int, at: datetime, audio_source_id: int | None = None
    ) -> TranscriptItem | None:
        """时间上离 `at` 最近的转写。标签落在静音段时的兜底。"""
        ...

    async def assign_speaker(
        self, *, user_id: int, from_speaker_id: int, to_speaker_id: int | None
    ) -> int:
        """改转写归属。`to_speaker_id=None` 用于删除说话人时置空。

        只给内存实现用：PG 版在 PgSpeakerRepo.merge 的事务里直接更新，
        跨表操作必须和删除同处一个事务，不能拆成两次调用。
        """
        ...

    async def delete_for_audio(
        self, *, user_id: int, audio_source_ids: list[int]
    ) -> int:
        """按音频源删除转写。PG 侧有级联，但内存实现没有，两边都显式调用以保持一致。"""
        ...

    async def update_text(
        self, *, user_id: int, stt_id: int, text: str | None = None, speaker_id: int | None = None
    ) -> bool:
        """返回是否命中。只更新非 None 的字段。"""
        ...

    async def list_transcripts(
        self,
        *,
        user_id: int,
        from_: datetime | None = None,
        to: datetime | None = None,
        speaker_id: int | None = None,
        cursor: int | None = None,
        limit: int = 50,
    ) -> tuple[list[TranscriptItem], int | None]:
        """按时间升序返回，游标为上一页最后一条 id。"""
        ...


@dataclass(frozen=True)
class PlaybackTarget:
    id: int
    audio_source_id: int
    audio_start_offset: int
    absolute_start: datetime


@dataclass(frozen=True)
class TranscriptItem:
    id: int
    audio_source_id: int
    text: str
    absolute_start: datetime
    absolute_end: datetime
    audio_start_offset: int
    audio_end_offset: int
    speaker_id: int | None
    speaker_label: str | None


class PgSttTextRepo:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def get_item(self, *, user_id: int, stt_id: int) -> TranscriptItem | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT id, text, absolute_start_datetime, absolute_end_datetime,
                       audio_source_id, audio_start_offset, audio_end_offset,
                       speaker_id, speaker_label
                  FROM stt_text
                 WHERE id = $1 AND user_id = $2
                """,
                stt_id,
                user_id,
            )
        return _row_to_item(row) if row else None

    async def list_by_ids(self, *, user_id: int, stt_ids: list[int]) -> list[TranscriptItem]:
        if not stt_ids:
            return []
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id, text, absolute_start_datetime, absolute_end_datetime,
                       audio_source_id, audio_start_offset, audio_end_offset,
                       speaker_id, speaker_label
                  FROM stt_text
                 WHERE user_id = $1 AND id = ANY($2::bigint[])
                """,
                user_id,
                stt_ids,
            )
        return [_row_to_item(row) for row in rows]

    async def list_ids_for_audio(
        self, *, user_id: int, audio_source_ids: list[int]
    ) -> list[int]:
        if not audio_source_ids:
            return []
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id FROM stt_text
                 WHERE user_id = $1 AND audio_source_id = ANY($2::bigint[])
                 ORDER BY id
                """,
                user_id,
                audio_source_ids,
            )
        return [int(r["id"]) for r in rows]

    async def delete_for_audio(self, *, user_id: int, audio_source_ids: list[int]) -> int:
        if not audio_source_ids:
            return 0
        async with self._pool.acquire() as conn:
            status = await conn.execute(
                "DELETE FROM stt_text WHERE user_id = $1 AND audio_source_id = ANY($2::bigint[])",
                user_id,
                audio_source_ids,
            )
        return int(status.split()[-1])

    async def search_text(
        self, *, user_id: int, keywords: list[str], limit: int
    ) -> list[TranscriptItem]:
        if not keywords:
            return []
        patterns = [f"%{_escape_like(k)}%" for k in keywords]
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id, text, absolute_start_datetime, absolute_end_datetime,
                       audio_source_id, audio_start_offset, audio_end_offset,
                       speaker_id, speaker_label
                  FROM stt_text
                 WHERE user_id = $1 AND text ILIKE ANY($2::text[])
                 ORDER BY absolute_start_datetime DESC, id DESC
                 LIMIT $3
                """,
                user_id,
                patterns,
                limit,
            )
        return [_row_to_item(r) for r in rows]

    async def find_covering(
        self, *, user_id: int, at: datetime, audio_source_id: int | None = None
    ) -> TranscriptItem | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT id, text, absolute_start_datetime, absolute_end_datetime,
                       audio_source_id, audio_start_offset, audio_end_offset,
                       speaker_id, speaker_label
                  FROM stt_text
                 WHERE user_id = $1
                   AND absolute_start_datetime <= $2
                   AND absolute_end_datetime > $2
                   AND ($3::bigint IS NULL OR audio_source_id = $3)
                 ORDER BY absolute_start_datetime DESC
                 LIMIT 1
                """,
                user_id,
                at,
                audio_source_id,
            )
        return _row_to_item(row) if row else None

    async def find_nearest(
        self, *, user_id: int, at: datetime, audio_source_id: int | None = None
    ) -> TranscriptItem | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT id, text, absolute_start_datetime, absolute_end_datetime,
                       audio_source_id, audio_start_offset, audio_end_offset,
                       speaker_id, speaker_label
                  FROM stt_text
                 WHERE user_id = $1
                   AND ($3::bigint IS NULL OR audio_source_id = $3)
                 ORDER BY abs(extract(epoch FROM (absolute_start_datetime - $2))), id
                 LIMIT 1
                """,
                user_id,
                at,
                audio_source_id,
            )
        return _row_to_item(row) if row else None

    async def assign_speaker(
        self, *, user_id: int, from_speaker_id: int, to_speaker_id: int | None
    ) -> int:
        async with self._pool.acquire() as conn:
            status = await conn.execute(
                "UPDATE stt_text SET speaker_id = $1 WHERE user_id = $2 AND speaker_id = $3",
                to_speaker_id,
                user_id,
                from_speaker_id,
            )
        return int(status.split()[-1])

    async def update_text(
        self, *, user_id: int, stt_id: int, text: str | None = None, speaker_id: int | None = None
    ) -> bool:
        args: list[object] = [stt_id, user_id]
        sets: list[str] = []
        if text is not None:
            args.append(text)
            sets.append(f"text = ${len(args)}")
        if speaker_id is not None:
            args.append(speaker_id)
            sets.append(f"speaker_id = ${len(args)}")
        if not sets:
            return False

        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"UPDATE stt_text SET {', '.join(sets)} WHERE id = $1 AND user_id = $2 RETURNING id",
                *args,
            )
        return row is not None

    async def list_transcripts(
        self,
        *,
        user_id: int,
        from_: datetime | None = None,
        to: datetime | None = None,
        speaker_id: int | None = None,
        cursor: int | None = None,
        limit: int = 50,
    ) -> tuple[list[TranscriptItem], int | None]:
        args: list[object] = [user_id]
        where = ["user_id = $1"]

        if from_ is not None:
            args.append(from_)
            where.append(f"absolute_start_datetime >= ${len(args)}")
        if to is not None:
            args.append(to)
            where.append(f"absolute_start_datetime < ${len(args)}")
        if speaker_id is not None:
            args.append(speaker_id)
            where.append(f"speaker_id = ${len(args)}")
        if cursor is not None:
            args.append(cursor)
            # 行值比较：与 ORDER BY 的键保持一致，否则翻页会漏或重。
            # 子查询也要带 user_id：只按 id 取排序参考，等于让别人的行影响
            # 自己这一页的起点（内容不泄漏，但翻页边界会泄漏）。
            where.append(
                f"(absolute_start_datetime, id) > "
                f"(SELECT absolute_start_datetime, id FROM stt_text "
                f"WHERE id = ${len(args)} AND user_id = $1)"
            )

        args.append(limit + 1)  # 多取一条判断是否还有下一页
        sql = f"""
            SELECT id, text, absolute_start_datetime, absolute_end_datetime,
                   audio_source_id, audio_start_offset, audio_end_offset,
                   speaker_id, speaker_label
              FROM stt_text
             WHERE {' AND '.join(where)}
             ORDER BY absolute_start_datetime, id
             LIMIT ${len(args)}
        """

        async with self._pool.acquire() as conn:
            records = await conn.fetch(sql, *args)

        has_more = len(records) > limit
        items = [_row_to_item(r) for r in records[:limit]]
        next_cursor = items[-1].id if has_more and items else None
        return items, next_cursor

    async def replace_for_audio(
        self, *, user_id: int, audio_source_id: int, rows: list[SttTextRow]
    ) -> int:
        async with self._pool.acquire() as conn, conn.transaction():
            await conn.execute(
                "DELETE FROM stt_text WHERE audio_source_id = $1 AND user_id = $2",
                audio_source_id,
                user_id,
            )
            if rows:
                await conn.executemany(
                    """
                    INSERT INTO stt_text
                        (user_id, audio_source_id, text,
                         absolute_start_datetime, absolute_end_datetime,
                         audio_start_offset, audio_end_offset, speaker_label)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                    """,
                    [
                        (
                            user_id,
                            audio_source_id,
                            row.text,
                            row.absolute_start,
                            row.absolute_end,
                            row.audio_start_offset,
                            row.audio_end_offset,
                            row.speaker_label,
                        )
                        for row in rows
                    ],
                )
        return len(rows)

    async def list_for_audio(
        self, *, user_id: int, audio_source_id: int
    ) -> list[SttTextRow]:
        async with self._pool.acquire() as conn:
            records = await conn.fetch(
                """
                SELECT text, absolute_start_datetime, absolute_end_datetime,
                       audio_start_offset, audio_end_offset, speaker_label
                  FROM stt_text
                 WHERE audio_source_id = $1 AND user_id = $2
                 ORDER BY audio_start_offset
                """,
                audio_source_id,
                user_id,
            )
        return [
            SttTextRow(
                text=r["text"],
                absolute_start=r["absolute_start_datetime"],
                absolute_end=r["absolute_end_datetime"],
                audio_start_offset=r["audio_start_offset"],
                audio_end_offset=r["audio_end_offset"],
                speaker_label=r["speaker_label"],
            )
            for r in records
        ]


class InMemorySttTextRepo:
    """内存实现。

    列表与 playback 必须共用同一套 id，否则客户端拿列表里的 id 去 playback 会 404。
    曾因为两处各自生成 id 出过这个问题，这里用单一 id 分配器避免复发。
    """

    def __init__(self) -> None:
        self._items: dict[int, TranscriptItem] = {}
        self._owners: dict[int, int] = {}
        self._next_id = 1

    async def replace_for_audio(
        self, *, user_id: int, audio_source_id: int, rows: list[SttTextRow]
    ) -> int:
        for item_id in [
            i for i, item in self._items.items() if item.audio_source_id == audio_source_id
        ]:
            del self._items[item_id]
            self._owners.pop(item_id, None)

        for row in rows:
            item = TranscriptItem(
                id=self._next_id,
                audio_source_id=audio_source_id,
                text=row.text,
                absolute_start=row.absolute_start,
                absolute_end=row.absolute_end,
                audio_start_offset=row.audio_start_offset,
                audio_end_offset=row.audio_end_offset,
                speaker_id=None,
                speaker_label=row.speaker_label,
            )
            self._items[item.id] = item
            self._owners[item.id] = user_id
            self._next_id += 1
        return len(rows)

    def _owned(self, user_id: int) -> list[TranscriptItem]:
        return [i for i in self._items.values() if self._owners.get(i.id) == user_id]

    async def list_by_ids(self, *, user_id: int, stt_ids: list[int]) -> list[TranscriptItem]:
        wanted = set(stt_ids)
        return [
            item
            for item_id, item in self._items.items()
            if item_id in wanted and self._owners.get(item_id) == user_id
        ]

    async def list_ids_for_audio(
        self, *, user_id: int, audio_source_ids: list[int]
    ) -> list[int]:
        wanted = set(audio_source_ids)
        return sorted(
            item_id
            for item_id, item in self._items.items()
            if item.audio_source_id in wanted and self._owners.get(item_id) == user_id
        )

    async def delete_for_audio(self, *, user_id: int, audio_source_ids: list[int]) -> int:
        wanted = set(audio_source_ids)
        doomed = [
            item_id
            for item_id, item in self._items.items()
            if item.audio_source_id in wanted and self._owners.get(item_id) == user_id
        ]
        for item_id in doomed:
            del self._items[item_id]
            self._owners.pop(item_id, None)
        return len(doomed)

    async def search_text(
        self, *, user_id: int, keywords: list[str], limit: int
    ) -> list[TranscriptItem]:
        if not keywords:
            return []
        lowered = [k.lower() for k in keywords]
        hits = [
            item
            for item in self._owned(user_id)
            if any(k in item.text.lower() for k in lowered)
        ]
        hits.sort(key=lambda i: (i.absolute_start, i.id), reverse=True)
        return hits[:limit]

    async def find_covering(
        self, *, user_id: int, at: datetime, audio_source_id: int | None = None
    ) -> TranscriptItem | None:
        matches = [
            item
            for item in self._owned(user_id)
            if item.absolute_start <= at
            and item.absolute_end > at
            and (audio_source_id is None or item.audio_source_id == audio_source_id)
        ]
        if not matches:
            return None
        matches.sort(key=lambda i: (i.absolute_start, i.id), reverse=True)
        return matches[0]

    async def find_nearest(
        self, *, user_id: int, at: datetime, audio_source_id: int | None = None
    ) -> TranscriptItem | None:
        candidates = [
            item
            for item in self._owned(user_id)
            if audio_source_id is None or item.audio_source_id == audio_source_id
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda i: (abs((i.absolute_start - at).total_seconds()), i.id))
        return candidates[0]

    async def assign_speaker(
        self, *, user_id: int, from_speaker_id: int, to_speaker_id: int | None
    ) -> int:
        moved = 0
        for item_id, item in list(self._items.items()):
            if item.speaker_id == from_speaker_id and self._owners.get(item_id) == user_id:
                self._items[item_id] = replace(item, speaker_id=to_speaker_id)
                moved += 1
        return moved

    async def list_for_audio(
        self, *, user_id: int, audio_source_id: int
    ) -> list[SttTextRow]:
        items = [
            i
            for i in self._owned(user_id)
            if i.audio_source_id == audio_source_id
        ]
        items.sort(key=lambda i: i.audio_start_offset)
        return [
            SttTextRow(
                text=i.text,
                absolute_start=i.absolute_start,
                absolute_end=i.absolute_end,
                audio_start_offset=i.audio_start_offset,
                audio_end_offset=i.audio_end_offset,
                speaker_label=i.speaker_label,
            )
            for i in items
        ]

    async def get_item(self, *, user_id: int, stt_id: int) -> TranscriptItem | None:
        item = self._items.get(stt_id)
        if item is None or self._owners.get(stt_id) != user_id:
            return None
        return item

    async def update_text(
        self, *, user_id: int, stt_id: int, text: str | None = None, speaker_id: int | None = None
    ) -> bool:
        item = await self.get_item(user_id=user_id, stt_id=stt_id)
        if item is None:
            return False
        if text is not None:
            item = replace(item, text=text)
        if speaker_id is not None:
            item = replace(item, speaker_id=speaker_id)
        self._items[stt_id] = item
        return True

    async def list_transcripts(
        self,
        *,
        user_id: int,
        from_: datetime | None = None,
        to: datetime | None = None,
        speaker_id: int | None = None,
        cursor: int | None = None,
        limit: int = 50,
    ) -> tuple[list[TranscriptItem], int | None]:
        items = self._owned(user_id)
        if from_ is not None:
            items = [i for i in items if i.absolute_start >= from_]
        if to is not None:
            items = [i for i in items if i.absolute_start < to]
        if speaker_id is not None:
            items = [i for i in items if i.speaker_id == speaker_id]
        items.sort(key=lambda i: (i.absolute_start, i.id))

        if cursor is not None:
            seen = [idx for idx, i in enumerate(items) if i.id == cursor]
            items = items[seen[0] + 1 :] if seen else items

        page = items[:limit]
        next_cursor = page[-1].id if len(items) > limit and page else None
        return page, next_cursor

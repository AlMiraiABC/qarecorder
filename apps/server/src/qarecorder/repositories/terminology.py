"""用户术语表。

作用有两个：检索时把术语当作精确召回的关键词（向量模型对罕见专名、项目号、人名的
表征很弱，但字面匹配很强），以及将来做查询改写时把口语写法归一到标准写法。

同一用户下 `vocab` 唯一：重复的词没有意义，也免得精确召回时同一条被计两次。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import asyncpg

COLUMNS = "id, user_id, vocab, description"


@dataclass
class Terminology:
    id: int
    user_id: int
    vocab: str
    description: str | None


def _row(row: asyncpg.Record) -> Terminology:
    return Terminology(
        id=row["id"],
        user_id=row["user_id"],
        vocab=row["vocab"],
        description=row["description"],
    )


class DuplicateVocabError(Exception):
    """同一用户下词条已存在。路由层转 409，而不是静默更新别人的词。"""


class TerminologyRepo(Protocol):
    async def create(
        self, *, user_id: int, vocab: str, description: str | None = None
    ) -> Terminology: ...

    async def list(self, *, user_id: int) -> list[Terminology]: ...

    async def get(self, *, user_id: int, term_id: int) -> Terminology | None: ...

    async def update(
        self, *, user_id: int, term_id: int, vocab: str | None, description: str | None
    ) -> Terminology | None: ...

    async def delete(self, *, user_id: int, term_id: int) -> bool: ...


class PgTerminologyRepo:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def create(
        self, *, user_id: int, vocab: str, description: str | None = None
    ) -> Terminology:
        async with self._pool.acquire() as conn:
            try:
                row = await conn.fetchrow(
                    f"""
                    INSERT INTO terminology (user_id, vocab, description)
                    VALUES ($1, $2, $3)
                    RETURNING {COLUMNS}
                    """,
                    user_id,
                    vocab,
                    description,
                )
            except asyncpg.UniqueViolationError as exc:
                raise DuplicateVocabError(vocab) from exc
        assert row is not None
        return _row(row)

    async def list(self, *, user_id: int) -> list[Terminology]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"SELECT {COLUMNS} FROM terminology WHERE user_id = $1 ORDER BY id", user_id
            )
        return [_row(r) for r in rows]

    async def get(self, *, user_id: int, term_id: int) -> Terminology | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"SELECT {COLUMNS} FROM terminology WHERE id = $1 AND user_id = $2",
                term_id,
                user_id,
            )
        return _row(row) if row else None

    async def update(
        self, *, user_id: int, term_id: int, vocab: str | None, description: str | None
    ) -> Terminology | None:
        args: list[object] = [term_id, user_id]
        sets: list[str] = []
        if vocab is not None:
            args.append(vocab)
            sets.append(f"vocab = ${len(args)}")
        if description is not None:
            args.append(description)
            sets.append(f"description = ${len(args)}")
        if not sets:
            return await self.get(user_id=user_id, term_id=term_id)

        async with self._pool.acquire() as conn:
            try:
                row = await conn.fetchrow(
                    f"""
                    UPDATE terminology SET {", ".join(sets)}
                     WHERE id = $1 AND user_id = $2
                    RETURNING {COLUMNS}
                    """,
                    *args,
                )
            except asyncpg.UniqueViolationError as exc:
                raise DuplicateVocabError(vocab or "") from exc
        return _row(row) if row else None

    async def delete(self, *, user_id: int, term_id: int) -> bool:
        async with self._pool.acquire() as conn:
            status = await conn.execute(
                "DELETE FROM terminology WHERE id = $1 AND user_id = $2", term_id, user_id
            )
        return bool(status.endswith(" 1"))


class InMemoryTerminologyRepo:
    def __init__(self) -> None:
        self._items: dict[int, Terminology] = {}
        self._next_id = 1

    async def create(
        self, *, user_id: int, vocab: str, description: str | None = None
    ) -> Terminology:
        if any(t.user_id == user_id and t.vocab == vocab for t in self._items.values()):
            raise DuplicateVocabError(vocab)
        term = Terminology(
            id=self._next_id, user_id=user_id, vocab=vocab, description=description
        )
        self._items[term.id] = term
        self._next_id += 1
        return term

    async def list(self, *, user_id: int) -> list[Terminology]:
        return sorted(
            (t for t in self._items.values() if t.user_id == user_id), key=lambda t: t.id
        )

    async def get(self, *, user_id: int, term_id: int) -> Terminology | None:
        term = self._items.get(term_id)
        return term if term and term.user_id == user_id else None

    async def update(
        self, *, user_id: int, term_id: int, vocab: str | None, description: str | None
    ) -> Terminology | None:
        term = await self.get(user_id=user_id, term_id=term_id)
        if term is None:
            return None
        if vocab is not None and any(
            t.user_id == user_id and t.vocab == vocab and t.id != term_id
            for t in self._items.values()
        ):
            raise DuplicateVocabError(vocab)
        if vocab is not None:
            term.vocab = vocab
        if description is not None:
            term.description = description
        return term

    async def delete(self, *, user_id: int, term_id: int) -> bool:
        term = self._items.get(term_id)
        if term is None or term.user_id != user_id:
            return False
        del self._items[term_id]
        return True

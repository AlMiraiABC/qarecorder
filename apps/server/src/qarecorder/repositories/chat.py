"""会话、消息与待确认动作。

写操作分两步是设计里最硬的一条约束（见 docs/server/agent.md）：模型可以**提议**
改名或打标签，但必须由用户点确认才落库。不接受「模型觉得该删就删了」这种情况。

状态机：

    pending --confirm--> done     （执行成功）
       |                   failed  （执行抛错）
       +--cancel--> cancelled
       +--超时----> expired       （按 expires_at 判定，不靠后台扫描）

`confirmed` 只在「用户已确认、执行还没结束」这个极短窗口里出现；最终态一定是
`done` / `failed`。这样「有没有真的生效」可以直接看状态，不必去比对业务数据。
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol

import asyncpg

ACTION_TYPES = ("rename_speaker", "add_tag")


@dataclass
class ChatSession:
    id: str
    user_id: int
    title: str | None
    created_at: object
    last_active_at: object


@dataclass
class ChatMessage:
    id: int
    session_id: str
    role: str
    content: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    tool_name: str | None = None
    created_at: object = None


@dataclass
class PendingAction:
    id: str
    user_id: int
    session_id: str | None
    action_type: str
    payload: dict[str, Any]
    preview: str
    status: str
    expires_at: datetime
    created_at: object = None
    resolved_at: datetime | None = None


def _payload(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        return dict(json.loads(value))
    return dict(value or {})


def _citations(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, str):
        return list(json.loads(value))
    return list(value)


class ChatRepo(Protocol):
    async def create_session(self, *, user_id: int, title: str | None = None) -> ChatSession: ...

    async def list_sessions(
        self, *, user_id: int, cursor: datetime | None = None, limit: int = 50
    ) -> tuple[list[ChatSession], datetime | None]: ...

    async def get_session(self, *, user_id: int, session_id: str) -> ChatSession | None: ...

    async def add_message(
        self,
        *,
        user_id: int,
        session_id: str,
        role: str,
        content: str,
        citations: list[dict[str, Any]] | None = None,
        tool_name: str | None = None,
    ) -> ChatMessage | None: ...

    async def list_messages(self, *, user_id: int, session_id: str) -> list[ChatMessage]: ...


class PendingActionRepo(Protocol):
    async def create(
        self,
        *,
        user_id: int,
        session_id: str | None,
        action_type: str,
        payload: dict[str, Any],
        preview: str,
        expires_at: datetime,
    ) -> PendingAction: ...

    async def get(self, *, user_id: int, action_id: str) -> PendingAction | None: ...

    async def resolve(self, *, action_id: str, status: str, expected: str) -> bool:
        """条件迁移：只有当前状态等于 `expected` 才改。返回是否迁移成功。

        确认流程要迁移两次（pending→confirmed→done），所以不能写死从 pending 迁出；
        但每次都必须校验前置状态，否则并发或重复点击会执行两次。
        """
        ...


SESSION_COLUMNS = "id, user_id, title, created_at, last_active_at"
MESSAGE_COLUMNS = "id, session_id, role, content, citations, tool_name, created_at"
ACTION_COLUMNS = (
    "id, user_id, session_id, action_type, payload, preview, status, "
    "expires_at, created_at, resolved_at"
)


def _session(row: asyncpg.Record) -> ChatSession:
    return ChatSession(
        id=str(row["id"]),
        user_id=row["user_id"],
        title=row["title"],
        created_at=row["created_at"],
        last_active_at=row["last_active_at"],
    )


def _message(row: asyncpg.Record) -> ChatMessage:
    return ChatMessage(
        id=row["id"],
        session_id=str(row["session_id"]),
        role=row["role"],
        content=row["content"],
        citations=_citations(row["citations"]),
        tool_name=row["tool_name"],
        created_at=row["created_at"],
    )


def _action(row: asyncpg.Record) -> PendingAction:
    return PendingAction(
        id=str(row["id"]),
        user_id=row["user_id"],
        session_id=str(row["session_id"]) if row["session_id"] else None,
        action_type=row["action_type"],
        payload=_payload(row["payload"]),
        preview=row["preview"],
        status=row["status"],
        expires_at=row["expires_at"],
        created_at=row["created_at"],
        resolved_at=row["resolved_at"],
    )


class PgChatRepo:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def create_session(self, *, user_id: int, title: str | None = None) -> ChatSession:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""
                INSERT INTO chat_session (id, user_id, title) VALUES ($1, $2, $3)
                RETURNING {SESSION_COLUMNS}
                """,
                uuid.uuid4(),
                user_id,
                title,
            )
        assert row is not None
        return _session(row)

    async def list_sessions(
        self, *, user_id: int, cursor: datetime | None = None, limit: int = 50
    ) -> tuple[list[ChatSession], datetime | None]:
        args: list[object] = [user_id]
        where = ["user_id = $1"]
        if cursor is not None:
            args.append(cursor)
            where.append(f"last_active_at < ${len(args)}")
        args.append(limit + 1)
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"""
                SELECT {SESSION_COLUMNS} FROM chat_session
                 WHERE {" AND ".join(where)}
                 ORDER BY last_active_at DESC
                 LIMIT ${len(args)}
                """,
                *args,
            )
        has_more = len(rows) > limit
        items = [_session(r) for r in rows[:limit]]
        return items, (items[-1].last_active_at if has_more and items else None)  # type: ignore[return-value]

    async def get_session(self, *, user_id: int, session_id: str) -> ChatSession | None:
        try:
            sid = uuid.UUID(session_id)
        except ValueError:
            return None
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"SELECT {SESSION_COLUMNS} FROM chat_session WHERE id = $1 AND user_id = $2",
                sid,
                user_id,
            )
        return _session(row) if row else None

    async def add_message(
        self,
        *,
        user_id: int,
        session_id: str,
        role: str,
        content: str,
        citations: list[dict[str, Any]] | None = None,
        tool_name: str | None = None,
    ) -> ChatMessage | None:
        session = await self.get_session(user_id=user_id, session_id=session_id)
        if session is None:
            return None
        async with self._pool.acquire() as conn, conn.transaction():
            row = await conn.fetchrow(
                f"""
                INSERT INTO chat_message (session_id, role, content, citations, tool_name)
                VALUES ($1, $2, $3, $4::jsonb, $5)
                RETURNING {MESSAGE_COLUMNS}
                """,
                uuid.UUID(session_id),
                role,
                content,
                json.dumps(citations, ensure_ascii=False) if citations else None,
                tool_name,
            )
            await conn.execute(
                "UPDATE chat_session SET last_active_at = now() WHERE id = $1",
                uuid.UUID(session_id),
            )
        assert row is not None
        return _message(row)

    async def list_messages(self, *, user_id: int, session_id: str) -> list[ChatMessage]:
        session = await self.get_session(user_id=user_id, session_id=session_id)
        if session is None:
            return []
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"SELECT {MESSAGE_COLUMNS} FROM chat_message WHERE session_id = $1 ORDER BY id",
                uuid.UUID(session_id),
            )
        return [_message(r) for r in rows]


class PgPendingActionRepo:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def create(
        self,
        *,
        user_id: int,
        session_id: str | None,
        action_type: str,
        payload: dict[str, Any],
        preview: str,
        expires_at: datetime,
    ) -> PendingAction:
        if action_type not in ACTION_TYPES:
            raise ValueError(f"未知的动作类型：{action_type}")
        async with self._pool.acquire() as conn, conn.transaction():
            # 同一会话只留一个待确认提议：新的顶替旧的（M6）。
            # 不这么做的话，用户会看到一个越堆越长的待确认列表，
            # 而每条都声称自己作用于「当前」状态。
            if session_id is not None:
                await conn.execute(
                    """
                    UPDATE pending_action
                       SET status = 'superseded', resolved_at = now()
                     WHERE session_id = $1 AND status = 'pending'
                    """,
                    uuid.UUID(session_id),
                )
            row = await conn.fetchrow(
                f"""
                INSERT INTO pending_action
                    (id, user_id, session_id, action_type, payload, preview, expires_at)
                VALUES ($1, $2, $3, $4, $5::jsonb, $6, $7)
                RETURNING {ACTION_COLUMNS}
                """,
                uuid.uuid4(),
                user_id,
                uuid.UUID(session_id) if session_id else None,
                action_type,
                json.dumps(payload, ensure_ascii=False),
                preview,
                expires_at,
            )
        assert row is not None
        return _action(row)

    async def get(self, *, user_id: int, action_id: str) -> PendingAction | None:
        try:
            aid = uuid.UUID(action_id)
        except ValueError:
            return None
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"SELECT {ACTION_COLUMNS} FROM pending_action WHERE id = $1 AND user_id = $2",
                aid,
                user_id,
            )
        return _action(row) if row else None

    async def resolve(self, *, action_id: str, status: str, expected: str) -> bool:
        async with self._pool.acquire() as conn:
            result = await conn.execute(
                """
                UPDATE pending_action
                   SET status = $2, resolved_at = now()
                 WHERE id = $1 AND status = $3
                """,
                uuid.UUID(action_id),
                status,
                expected,
            )
        return bool(result.endswith(" 1"))


class InMemoryChatRepo:
    def __init__(self) -> None:
        self._sessions: dict[str, ChatSession] = {}
        self._owners: dict[str, int] = {}
        self._messages: list[ChatMessage] = []
        self._next_message_id = 1

    async def create_session(self, *, user_id: int, title: str | None = None) -> ChatSession:
        session = ChatSession(
            id=str(uuid.uuid4()),
            user_id=user_id,
            title=title,
            created_at=None,
            last_active_at=None,
        )
        self._sessions[session.id] = session
        self._owners[session.id] = user_id
        return session

    async def list_sessions(
        self, *, user_id: int, cursor: datetime | None = None, limit: int = 50
    ) -> tuple[list[ChatSession], datetime | None]:
        owned = [s for s in self._sessions.values() if self._owners.get(s.id) == user_id]
        return owned[:limit], None

    async def get_session(self, *, user_id: int, session_id: str) -> ChatSession | None:
        session = self._sessions.get(session_id)
        return session if session and self._owners.get(session_id) == user_id else None

    async def add_message(
        self,
        *,
        user_id: int,
        session_id: str,
        role: str,
        content: str,
        citations: list[dict[str, Any]] | None = None,
        tool_name: str | None = None,
    ) -> ChatMessage | None:
        if await self.get_session(user_id=user_id, session_id=session_id) is None:
            return None
        message = ChatMessage(
            id=self._next_message_id,
            session_id=session_id,
            role=role,
            content=content,
            citations=list(citations or []),
            tool_name=tool_name,
        )
        self._next_message_id += 1
        self._messages.append(message)
        return message

    async def list_messages(self, *, user_id: int, session_id: str) -> list[ChatMessage]:
        if await self.get_session(user_id=user_id, session_id=session_id) is None:
            return []
        return [m for m in self._messages if m.session_id == session_id]


class InMemoryPendingActionRepo:
    def __init__(self) -> None:
        self._items: dict[str, PendingAction] = {}

    async def create(
        self,
        *,
        user_id: int,
        session_id: str | None,
        action_type: str,
        payload: dict[str, Any],
        preview: str,
        expires_at: datetime,
    ) -> PendingAction:
        if action_type not in ACTION_TYPES:
            raise ValueError(f"未知的动作类型：{action_type}")
        if session_id is not None:
            # 同一会话只留一个待确认提议，新的顶替旧的（M6）
            for existing in self._items.values():
                if existing.session_id == session_id and existing.status == "pending":
                    existing.status = "superseded"
        action = PendingAction(
            id=str(uuid.uuid4()),
            user_id=user_id,
            session_id=session_id,
            action_type=action_type,
            payload=dict(payload),
            preview=preview,
            status="pending",
            expires_at=expires_at,
        )
        self._items[action.id] = action
        return action

    async def get(self, *, user_id: int, action_id: str) -> PendingAction | None:
        action = self._items.get(action_id)
        return action if action and action.user_id == user_id else None

    async def resolve(self, *, action_id: str, status: str, expected: str) -> bool:
        action = self._items.get(action_id)
        if action is None or action.status != expected:
            return False
        action.status = status
        action.resolved_at = datetime.now().astimezone()
        return True

"""智能体会话。

**没有 LLM 时这个端点不生成答案**，只回检索片段——这正是设计里写明的降级路径
（「放弃生成，改为返回检索到的片段列表」）。事件流格式仍按契约，客户端不用改。

所以这里发的事件是：
    citation  每条命中一段（带 transcriptId / absoluteTime / speaker）
    action_proposed  仅当消息里出现非常明确的写操作句式
    done      本轮结束

没有 `token` 事件：那是模型逐字输出，现在没有模型。

写操作提议用**保守的规则匹配**，不猜。宁可漏（用户自己去页面上操作），
也不要把「张三改名了吗」当成「把张三改名」。
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

from qarecorder.generation import (
    ExtractiveGenerator,
    GenerationRequest,
    GenerationResult,
    Generator,
    citations_to_payload,
    fallback_answer,
    validate_citations,
)

from .deps import CurrentUserDep
from .errors import AppError

router = APIRouter(tags=["chat"])

ACTION_TTL = timedelta(minutes=5)

# 只认「把 X 改名为 Y」这种陈述句式；问句带「吗/？」一律不匹配
_RENAME = re.compile(r"把\s*(?P<who>[^\s，,。]{1,20})\s*(?:改名|改叫|重命名)(?:为|成|叫)\s*(?P<name>[^\s，,。]{1,20})")


class ApiModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class ChatSessionOut(ApiModel):
    id: str
    title: str | None = None
    last_active_at: datetime | None = None


class ChatSessionList(ApiModel):
    items: list[ChatSessionOut]
    next_cursor: datetime | None = None


class ChatMessageOut(ApiModel):
    id: int
    role: str
    content: str
    citations: list[dict[str, Any]] = Field(default_factory=list)


class ChatSessionDetail(ApiModel):
    id: str
    messages: list[ChatMessageOut]


class SendMessage(ApiModel):
    content: str = Field(min_length=1, max_length=2000)


def _res(request: Request) -> Any:
    return request.app.state.res


ResDep = Annotated[Any, Depends(_res)]


def _chat(res: Any) -> Any:
    repo = getattr(res, "chat", None)
    if repo is None:
        raise AppError(501, "会话未启用", "未配置 chat 仓储")
    return repo


@router.get("/v1/chat/sessions", response_model=ChatSessionList)
async def list_chat_sessions(
    user: CurrentUserDep,
    res: ResDep,
    cursor: Annotated[datetime | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> ChatSessionList:
    sessions, next_cursor = await _chat(res).list_sessions(
        user_id=user.user_id, cursor=cursor, limit=limit
    )
    return ChatSessionList(
        items=[
            ChatSessionOut(
                id=s.id,
                title=s.title,
                last_active_at=s.last_active_at
                if isinstance(s.last_active_at, datetime)
                else None,
            )
            for s in sessions
        ],
        next_cursor=next_cursor if isinstance(next_cursor, datetime) else None,
    )


@router.post("/v1/chat/sessions", status_code=201)
async def create_chat_session(user: CurrentUserDep, res: ResDep) -> dict[str, str]:
    session = await _chat(res).create_session(user_id=user.user_id)
    return {"id": session.id}


@router.get("/v1/chat/sessions/{session_id}", response_model=ChatSessionDetail)
async def get_chat_session(
    session_id: str, user: CurrentUserDep, res: ResDep
) -> ChatSessionDetail:
    chat = _chat(res)
    session = await chat.get_session(user_id=user.user_id, session_id=session_id)
    if session is None:
        raise AppError(404, "会话不存在")

    messages = await chat.list_messages(user_id=user.user_id, session_id=session_id)
    return ChatSessionDetail(
        id=session.id,
        messages=[
            ChatMessageOut(
                id=m.id, role=m.role, content=m.content, citations=m.citations
            )
            for m in messages
        ],
    )


@router.post("/v1/chat/sessions/{session_id}/messages")
async def send_chat_message(
    session_id: str, payload: SendMessage, user: CurrentUserDep, res: ResDep
) -> StreamingResponse:
    chat = _chat(res)
    session = await chat.get_session(user_id=user.user_id, session_id=session_id)
    if session is None:
        raise AppError(404, "会话不存在")

    await chat.add_message(
        user_id=user.user_id, session_id=session_id, role="user", content=payload.content
    )

    return StreamingResponse(
        _stream(
            res=res,
            user_id=user.user_id,
            session_id=session_id,
            content=payload.content,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _stream(
    *, res: Any, user_id: int, session_id: str, content: str
) -> AsyncIterator[bytes]:
    hits = await _retrieve(res=res, user_id=user_id, query=content)
    request = GenerationRequest(question=content, hits=hits)

    result, degraded = await _generate(res=res, request=request)

    # 引用事件先发：客户端可以先渲染可点的时间轴，再等答案
    for citation in result.citations:
        hit = next((h for h in hits if h.item.id == citation.transcript_id), None)
        yield _event(
            "citation",
            {
                "transcriptId": citation.transcript_id,
                "absoluteTime": citation.absolute_time.isoformat(),
                "speaker": citation.speaker,
                "text": hit.item.text if hit else None,
                "audioSourceId": hit.item.audio_source_id if hit else None,
                "audioStartOffset": hit.item.audio_start_offset if hit else None,
            },
        )

    # 逐块发，客户端不需要为「一次性返回」写两套渲染
    for chunk in _split(result.answer, size=24):
        yield _event("token", {"text": chunk})

    action = await _propose_action(res=res, user_id=user_id, session_id=session_id, text=content)
    if action is not None:
        yield _event(
            "action_proposed",
            {
                "actionId": action.id,
                "actionType": action.action_type,
                "preview": action.preview,
                "expiresAt": action.expires_at.isoformat(),
            },
        )

    assistant = await res.chat.add_message(
        user_id=user_id,
        session_id=session_id,
        role="assistant",
        content=result.answer,
        citations=citations_to_payload(result.citations),
    )
    yield _event(
        "done",
        {
            "messageId": assistant.id if assistant else None,
            "degraded": degraded,
        },
    )


async def _generate(
    *, res: Any, request: GenerationRequest
) -> tuple[GenerationResult, bool]:
    """生成并校验引用。校验不过重试一次，再不过就退化为片段列表。

    退化时 `degraded=True`，客户端据此提示「这是原文，不是答案」。
    """
    generator: Generator | None = getattr(res, "generator", None)
    if generator is None:
        return fallback_answer(request.hits), True
    if not request.hits:
        return GenerationResult(answer="没有找到相关记录。"), True

    last_reason = ""
    for _ in range(2):
        try:
            result = await generator.generate(request)
        except Exception as exc:  # 模型/网络问题不能把整个会话打断
            last_reason = f"{type(exc).__name__}: {exc}"
            continue
        ok, reason = validate_citations(result, request)
        if ok:
            return result, isinstance(generator, ExtractiveGenerator)
        last_reason = reason

    fallback = fallback_answer(request.hits)
    return (
        GenerationResult(
            answer=f"{fallback.answer}\n（引用校验未通过：{last_reason}）",
            citations=fallback.citations,
        ),
        True,
    )


def _split(text: str, *, size: int) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)] or [""]


def _event(name: str, data: dict[str, Any]) -> bytes:
    body = json.dumps(data, ensure_ascii=False)
    return f"event: {name}\ndata: {body}\n\n".encode()


async def _retrieve(*, res: Any, user_id: int, query: str) -> list[Any]:
    service = getattr(res, "search", None)
    if service is None:
        return []
    return list(await service.search(user_id=user_id, query=query, top_k=5))


async def _propose_action(
    *, res: Any, user_id: int, session_id: str, text: str
) -> Any:
    """只在句式非常明确时提议，且只提议、不执行。"""
    actions = getattr(res, "actions", None)
    if actions is None or "吗" in text or "？" in text or "?" in text:
        return None

    match = _RENAME.search(text)
    if match and getattr(res, "speakers", None) is not None:
        who = match.group("who").strip()
        new_name = match.group("name").strip()
        candidates = await res.speakers.list(user_id=user_id)
        target = next((s for s in candidates if s.name == who), None)
        if target is None:
            return None
        return await actions.create(
            user_id=user_id,
            session_id=session_id,
            action_type="rename_speaker",
            payload={"speakerId": target.id, "name": new_name},
            preview=f"把说话人「{who}」改名为「{new_name}」",
            expires_at=datetime.now(UTC) + ACTION_TTL,
        )

    return None

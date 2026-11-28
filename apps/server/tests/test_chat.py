"""会话与待确认动作。

这里最需要保护的是「提议不等于执行」：建了一个 pending_action，在 confirm 之前
业务数据必须一动不动。以及状态机：重复确认、取消后再确认、过期确认都不能重复执行。
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest
from httpx import ASGITransport, AsyncClient

from qarecorder.actions import ActionExecutor
from qarecorder.config import Settings
from qarecorder.generation import ExtractiveGenerator
from qarecorder.main import Resources, create_app
from qarecorder.repositories import (
    InMemoryChatRepo,
    InMemoryPendingActionRepo,
    InMemorySpeakerRepo,
    InMemorySttTextRepo,
    InMemoryTagRepo,
)

BASE = datetime(2026, 11, 23, 1, 0, tzinfo=UTC)
EXPIRES = datetime.now(UTC) + timedelta(minutes=10)


@pytest.fixture
def chat_resources(
    resources: Resources, stt_repo: InMemorySttTextRepo
) -> Resources:
    speakers = InMemorySpeakerRepo(stt_repo)
    tags = InMemoryTagRepo()
    resources.speakers = speakers
    resources.tags = tags
    resources.chat = InMemoryChatRepo()
    resources.actions = InMemoryPendingActionRepo()
    resources.action_executor = ActionExecutor(speakers=speakers, tags=tags)
    return resources


@pytest.fixture
async def chat_client(settings: Settings, chat_resources: Resources) -> AsyncIterator[AsyncClient]:
    app = create_app(settings, resources=chat_resources)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client


async def _make_action(
    resources: Resources,
    *,
    user_id: int = 1,
    action_type: str = "rename_speaker",
    payload: dict[str, object] | None = None,
    expires_at: datetime = EXPIRES,
) -> str:
    action = await resources.actions.create(  # type: ignore[union-attr]
        user_id=user_id,
        session_id=None,
        action_type=action_type,
        payload=payload or {},
        preview="测试提议",
        expires_at=expires_at,
    )
    return action.id


async def test_create_and_get_session(
    chat_client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    created = await chat_client.post("/v1/chat/sessions", headers=auth_headers)
    assert created.status_code == 201
    session_id = created.json()["id"]

    detail = await chat_client.get(f"/v1/chat/sessions/{session_id}", headers=auth_headers)

    assert detail.status_code == 200
    assert detail.json() == {"id": session_id, "messages": []}


async def test_session_is_scoped_to_owner(
    chat_client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    created = await chat_client.post("/v1/chat/sessions", headers=auth_headers)
    session_id = created.json()["id"]

    response = await chat_client.get(
        "/v1/chat/sessions/00000000-0000-0000-0000-000000000000", headers=auth_headers
    )
    assert response.status_code == 404

    my_sessions = await chat_client.get("/v1/chat/sessions", headers=auth_headers)
    assert [s["id"] for s in my_sessions.json()["items"]] == [session_id]


async def test_message_stream_emits_done_without_llm(
    chat_client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    created = await chat_client.post("/v1/chat/sessions", headers=auth_headers)
    session_id = created.json()["id"]

    async with chat_client.stream(
        "POST",
        f"/v1/chat/sessions/{session_id}/messages",
        headers=auth_headers,
        json={"content": "预算多少钱"},
    ) as response:
        assert response.status_code == 200
        body = "".join([chunk async for chunk in response.aiter_text()])

    assert "event: done" in body
    # 没有生成器时走降级答案：文案仍通过 token 下发（客户端只需一种渲染路径），
    # 但 degraded=true 告诉前端「这不是模型答案」
    assert "event: token" in body
    assert "没有找到相关记录" in body
    assert '"degraded": true' in body

    detail = await chat_client.get(f"/v1/chat/sessions/{session_id}", headers=auth_headers)
    roles = [m["role"] for m in detail.json()["messages"]]
    assert roles == ["user", "assistant"]


async def test_extractive_generator_streams_tokens_with_citations(
    chat_client: AsyncClient,
    auth_headers: dict[str, str],
    chat_resources: Resources,
    audio_repo: object,
    stt_repo: object,
) -> None:
    from datetime import timedelta

    from fakes import CharBigramEmbedder

    from qarecorder.repositories import drafts_to_rows
    from qarecorder.retrieval import InMemoryVectorIndex, SearchService
    from qarecorder.transcribe import SttDraft

    row = await audio_repo.create(  # type: ignore[attr-defined]
        user_id=1,
        absolute_start=BASE,
        absolute_end=BASE + timedelta(minutes=5),
        metadata={},
    )
    await audio_repo.mark_ready(  # type: ignore[attr-defined]
        audio_id=row.id, path=f"1/{row.id}/audio", size_bytes=10, sha256="0" * 64
    )
    await stt_repo.replace_for_audio(  # type: ignore[attr-defined]
        user_id=1,
        audio_source_id=row.id,
        rows=drafts_to_rows(
            [SttDraft(text="预算我这边初步估了三十万", audio_start_ms=0, audio_end_ms=1000)],
            audio_absolute_start=BASE,
        ),
    )

    embedder = CharBigramEmbedder()
    chat_resources.search = SearchService(
        embedder=embedder,
        index=InMemoryVectorIndex(model_id=embedder.model_id, dim=embedder.dim),
        stt_repo=stt_repo,  # type: ignore[arg-type]
        now_fn=lambda: BASE,
    )
    chat_resources.generator = ExtractiveGenerator()

    created = await chat_client.post("/v1/chat/sessions", headers=auth_headers)
    session_id = created.json()["id"]
    async with chat_client.stream(
        "POST",
        f"/v1/chat/sessions/{session_id}/messages",
        headers=auth_headers,
        json={"content": "预算多少钱"},
    ) as response:
        body = "".join([chunk async for chunk in response.aiter_text()])

    assert "event: citation" in body
    assert "event: token" in body
    assert '"degraded": true' in body
    assert "候选原话" in body
    assert "尚未判断能否回答" in body
    assert "预算我这边初步估了三十万" in body

    unrelated = await chat_client.post(
        f"/v1/chat/sessions/{session_id}/messages",
        headers=auth_headers,
        json={"content": "推荐的数据库备份软件叫什么？"},
    )
    assert unrelated.status_code == 200
    assert "event: citation" in unrelated.text
    assert "尚未判断能否回答" in unrelated.text
    assert '"degraded": true' in unrelated.text

    detail = await chat_client.get(f"/v1/chat/sessions/{session_id}", headers=auth_headers)
    last_message = detail.json()["messages"][-1]
    assert "候选原话" in last_message["content"]
    assert last_message["citations"]


async def test_empty_retrieval_skips_generator(
    chat_resources: Resources,
) -> None:
    from qarecorder.api.chat import _generate
    from qarecorder.generation import GenerationRequest, GenerationResult

    calls: list[GenerationRequest] = []

    class UnexpectedGenerator:
        model_id = "unexpected"

        async def generate(self, request: GenerationRequest) -> GenerationResult:
            calls.append(request)
            raise AssertionError("空检索不应调用生成器")

    chat_resources.generator = UnexpectedGenerator()
    result, degraded = await _generate(
        res=chat_resources, request=GenerationRequest(question="没有记录的问题", hits=[])
    )
    assert result.answer == "没有找到相关记录。"
    assert result.citations == []
    assert degraded
    assert calls == []


async def test_new_proposal_supersedes_pending_in_same_session(
    chat_resources: Resources,
) -> None:
    """同一会话最多留一个待确认提议，否则用户会看到越堆越多、都在声称作用于当前状态。"""
    actions = chat_resources.actions
    assert actions is not None
    session = await chat_resources.chat.create_session(user_id=1)  # type: ignore[union-attr]

    first = await actions.create(
        user_id=1,
        session_id=session.id,
        action_type="rename_speaker",
        payload={"speakerId": 1, "name": "甲"},
        preview="改成甲",
        expires_at=EXPIRES,
    )
    second = await actions.create(
        user_id=1,
        session_id=session.id,
        action_type="rename_speaker",
        payload={"speakerId": 1, "name": "乙"},
        preview="改成乙",
        expires_at=EXPIRES,
    )

    stale = await actions.get(user_id=1, action_id=first.id)
    assert stale is not None and stale.status == "superseded"
    fresh = await actions.get(user_id=1, action_id=second.id)
    assert fresh is not None and fresh.status == "pending"


async def test_superseded_proposal_cannot_be_confirmed(
    chat_client: AsyncClient, chat_resources: Resources, auth_headers: dict[str, str]
) -> None:
    actions = chat_resources.actions
    assert actions is not None
    session = await chat_resources.chat.create_session(user_id=1)  # type: ignore[union-attr]

    first = await actions.create(
        user_id=1,
        session_id=session.id,
        action_type="rename_speaker",
        payload={"speakerId": 1, "name": "甲"},
        preview="改成甲",
        expires_at=EXPIRES,
    )
    await actions.create(
        user_id=1,
        session_id=session.id,
        action_type="rename_speaker",
        payload={"speakerId": 1, "name": "乙"},
        preview="改成乙",
        expires_at=EXPIRES,
    )

    response = await chat_client.post(
        f"/v1/actions/{first.id}/confirm", headers=auth_headers
    )

    assert response.status_code == 409
    assert "superseded" in response.json()["detail"]


async def test_action_ttl_is_five_minutes(
    chat_client: AsyncClient,
    chat_resources: Resources,
    auth_headers: dict[str, str],
) -> None:
    """规格是 5 分钟：留太久，用户回头点确认时状态早已不是他看到的那个。"""
    from qarecorder.api.chat import ACTION_TTL

    assert timedelta(minutes=5) == ACTION_TTL

    speakers = chat_resources.speakers
    assert speakers is not None
    await speakers.create(user_id=1, name="spk0", is_placeholder=True, voiceprint_ref=None)
    session = await chat_resources.chat.create_session(user_id=1)  # type: ignore[union-attr]

    async with chat_client.stream(
        "POST",
        f"/v1/chat/sessions/{session.id}/messages",
        headers=auth_headers,
        json={"content": "把 spk0 改名为张三"},
    ) as response:
        body = "".join([chunk async for chunk in response.aiter_text()])

    assert "event: action_proposed" in body
    payload = [
        line[len("data: ") :] for line in body.splitlines() if line.startswith("data: ")
    ]
    proposed = next(json.loads(p) for p in payload if '"expiresAt"' in p)
    expires = datetime.fromisoformat(proposed["expiresAt"])
    remaining = expires - datetime.now(UTC)
    assert timedelta(minutes=4) < remaining <= timedelta(minutes=5, seconds=5)


async def test_confirm_executes_rename(
    chat_client: AsyncClient,
    auth_headers: dict[str, str],
    chat_resources: Resources,
) -> None:
    speaker = await chat_resources.speakers.create(  # type: ignore[union-attr]
        user_id=1, name="spk0", voiceprint_ref=None, is_placeholder=True
    )
    action_id = await _make_action(
        chat_resources, payload={"speakerId": speaker.id, "name": "张三"}
    )

    # 确认前：业务数据一动不动
    before = await chat_resources.speakers.list(user_id=1)  # type: ignore[union-attr]
    assert before[0].name == "spk0"

    response = await chat_client.post(
        f"/v1/actions/{action_id}/confirm", headers=auth_headers
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "done"
    assert "张三" in body["detail"]

    after = await chat_resources.speakers.list(user_id=1)  # type: ignore[union-attr]
    assert after[0].name == "张三"


async def test_confirm_adds_tag(
    chat_client: AsyncClient,
    auth_headers: dict[str, str],
    chat_resources: Resources,
) -> None:
    action_id = await _make_action(
        chat_resources,
        action_type="add_tag",
        payload={
            "name": "定了预算",
            "absoluteDateTime": "2026-11-23T01:00:09Z",
            "audioSourceId": 1,
            "audioOffset": 9500,
        },
    )

    response = await chat_client.post(
        f"/v1/actions/{action_id}/confirm", headers=auth_headers
    )

    assert response.status_code == 200
    assert response.json()["status"] == "done"
    tags = await chat_resources.tags.list(user_id=1)  # type: ignore[union-attr]
    assert [t.name for t in tags] == ["定了预算"]


async def test_failed_action_reports_failed_not_raises(
    chat_client: AsyncClient,
    auth_headers: dict[str, str],
    chat_resources: Resources,
) -> None:
    action_id = await _make_action(
        chat_resources, payload={"speakerId": 999, "name": "谁"}
    )

    response = await chat_client.post(
        f"/v1/actions/{action_id}/confirm", headers=auth_headers
    )

    assert response.status_code == 200
    assert response.json()["status"] == "failed"
    assert "不存在" in response.json()["detail"]


async def test_second_confirm_is_rejected(
    chat_client: AsyncClient,
    auth_headers: dict[str, str],
    chat_resources: Resources,
) -> None:
    speaker = await chat_resources.speakers.create(  # type: ignore[union-attr]
        user_id=1, name="spk0", voiceprint_ref=None, is_placeholder=True
    )
    action_id = await _make_action(
        chat_resources, payload={"speakerId": speaker.id, "name": "张三"}
    )

    first = await chat_client.post(f"/v1/actions/{action_id}/confirm", headers=auth_headers)
    second = await chat_client.post(f"/v1/actions/{action_id}/confirm", headers=auth_headers)

    assert first.status_code == 200
    # 重复点击不能执行两次
    assert second.status_code == 409


async def test_cancel_then_confirm_is_rejected(
    chat_client: AsyncClient,
    auth_headers: dict[str, str],
    chat_resources: Resources,
) -> None:
    action_id = await _make_action(chat_resources, payload={"speakerId": 1, "name": "x"})

    cancelled = await chat_client.post(
        f"/v1/actions/{action_id}/cancel", headers=auth_headers
    )
    confirmed = await chat_client.post(
        f"/v1/actions/{action_id}/confirm", headers=auth_headers
    )

    assert cancelled.status_code == 204
    assert confirmed.status_code == 409
    assert "cancelled" in confirmed.json()["detail"]


async def test_expired_action_is_marked_and_rejected(
    chat_client: AsyncClient,
    auth_headers: dict[str, str],
    chat_resources: Resources,
) -> None:
    action_id = await _make_action(
        chat_resources,
        payload={"speakerId": 1, "name": "x"},
        expires_at=datetime.now(UTC) - timedelta(seconds=1),
    )

    response = await chat_client.post(
        f"/v1/actions/{action_id}/confirm", headers=auth_headers
    )

    assert response.status_code == 409
    action = await chat_resources.actions.get(user_id=1, action_id=action_id)  # type: ignore[union-attr]
    assert action is not None
    # 过期要写成状态，而不是每次请求都重新判定
    assert action.status == "expired"


async def test_unknown_action_returns_404(
    chat_client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    response = await chat_client.post(
        "/v1/actions/00000000-0000-0000-0000-000000000000/confirm", headers=auth_headers
    )

    assert response.status_code == 404


async def test_assign_speaker_only_touches_own_rows(
    chat_resources: Resources,
) -> None:
    stt_repo = chat_resources.stt_repo
    assert await stt_repo.assign_speaker(
        user_id=1, from_speaker_id=5, to_speaker_id=6
    ) == 0


async def test_rename_intent_proposes_action_without_executing(
    chat_client: AsyncClient,
    auth_headers: dict[str, str],
    chat_resources: Resources,
) -> None:
    await chat_resources.speakers.create(  # type: ignore[union-attr]
        user_id=1, name="spk0", voiceprint_ref=None, is_placeholder=True
    )
    created = await chat_client.post("/v1/chat/sessions", headers=auth_headers)
    session_id = created.json()["id"]

    async with chat_client.stream(
        "POST",
        f"/v1/chat/sessions/{session_id}/messages",
        headers=auth_headers,
        json={"content": "把 spk0 改名为张三"},
    ) as response:
        body = "".join([chunk async for chunk in response.aiter_text()])

    assert "event: action_proposed" in body
    # 只是提议：名字还没变
    speakers = await chat_resources.speakers.list(user_id=1)  # type: ignore[union-attr]
    assert speakers[0].name == "spk0"

    payload = next(
        line[len("data: "):]
        for line in body.splitlines()
        if line.startswith("data: ") and "actionId" in line
    )
    action_id = json.loads(payload)["actionId"]

    confirmed = await chat_client.post(
        f"/v1/actions/{action_id}/confirm", headers=auth_headers
    )
    assert confirmed.json()["status"] == "done"
    speakers = await chat_resources.speakers.list(user_id=1)  # type: ignore[union-attr]
    assert speakers[0].name == "张三"


async def test_question_form_is_not_treated_as_command(
    chat_client: AsyncClient,
    auth_headers: dict[str, str],
    chat_resources: Resources,
) -> None:
    await chat_resources.speakers.create(  # type: ignore[union-attr]
        user_id=1, name="spk0", voiceprint_ref=None, is_placeholder=True
    )
    created = await chat_client.post("/v1/chat/sessions", headers=auth_headers)
    session_id = created.json()["id"]

    async with chat_client.stream(
        "POST",
        f"/v1/chat/sessions/{session_id}/messages",
        headers=auth_headers,
        json={"content": "把 spk0 改名为张三了吗？"},
    ) as response:
        body = "".join([chunk async for chunk in response.aiter_text()])

    # 问句不能被当成命令：误判会直接改掉用户的数据
    assert "event: action_proposed" not in body

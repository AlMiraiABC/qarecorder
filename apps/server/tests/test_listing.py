"""列表接口：分页、时间过滤、标签不支持时的显式拒绝。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from httpx import AsyncClient

from qarecorder.repositories import (
    InMemoryAudioSourceRepo,
    InMemorySttTextRepo,
    drafts_to_rows,
)
from qarecorder.transcribe import SttDraft

BASE = datetime(2026, 11, 23, 1, 0, tzinfo=UTC)


async def _seed(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    *,
    offset_minutes: int,
    texts: list[str],
) -> int:
    start = BASE + timedelta(minutes=offset_minutes)
    row = await audio_repo.create(
        user_id=1, absolute_start=start, absolute_end=start + timedelta(minutes=1), metadata={}
    )
    await audio_repo.mark_ready(
        audio_id=row.id, path=f"1/{row.id}/audio", size_bytes=10, sha256="0" * 64
    )
    await stt_repo.replace_for_audio(
        user_id=1,
        audio_source_id=row.id,
        rows=drafts_to_rows(
            [
                SttDraft(text=t, audio_start_ms=i * 1000, audio_end_ms=i * 1000 + 500)
                for i, t in enumerate(texts)
            ],
            audio_absolute_start=start,
        ),
    )
    return row.id


async def test_list_transcripts_returns_time_ordered(
    client: AsyncClient, auth_headers: dict[str, str], *_: object
) -> None:
    response = await client.get("/v1/transcripts", headers=auth_headers)

    assert response.status_code == 200
    assert response.json() == {"items": [], "nextCursor": None}


async def test_list_transcripts_across_sources(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
) -> None:
    first = await _seed(audio_repo, stt_repo, offset_minutes=0, texts=["甲", "乙"])
    second = await _seed(audio_repo, stt_repo, offset_minutes=10, texts=["丙"])

    response = await client.get("/v1/transcripts", headers=auth_headers)

    assert response.status_code == 200
    items = response.json()["items"]
    assert [i["text"] for i in items] == ["甲", "乙", "丙"]
    assert {i["audioSourceId"] for i in items} == {first, second}
    # 时间必须单调不减
    times = [i["absoluteStartDateTime"] for i in items]
    assert times == sorted(times)


async def test_list_transcripts_time_filter(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
) -> None:
    await _seed(audio_repo, stt_repo, offset_minutes=0, texts=["早"])
    await _seed(audio_repo, stt_repo, offset_minutes=30, texts=["晚"])

    response = await client.get(
        "/v1/transcripts",
        headers=auth_headers,
        params={"from": (BASE + timedelta(minutes=20)).isoformat()},
    )

    assert [i["text"] for i in response.json()["items"]] == ["晚"]


async def test_list_transcripts_pagination(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
) -> None:
    await _seed(audio_repo, stt_repo, offset_minutes=0, texts=["一", "二", "三", "四"])

    first = await client.get(
        "/v1/transcripts", headers=auth_headers, params={"limit": 2}
    )
    body = first.json()
    assert [i["text"] for i in body["items"]] == ["一", "二"]
    assert body["nextCursor"] is not None

    second = await client.get(
        "/v1/transcripts",
        headers=auth_headers,
        params={"limit": 2, "cursor": body["nextCursor"]},
    )
    body2 = second.json()
    assert [i["text"] for i in body2["items"]] == ["三", "四"]
    assert body2["nextCursor"] is None


async def test_list_transcripts_rejects_tag_filter(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    response = await client.get("/v1/transcripts", headers=auth_headers, params={"tagId": 1})

    assert response.status_code == 501
    assert response.headers["content-type"].startswith("application/problem+json")


async def test_list_transcripts_requires_auth(client: AsyncClient) -> None:
    assert (await client.get("/v1/transcripts")).status_code == 401


async def test_list_transcripts_rejects_bad_limit(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    response = await client.get("/v1/transcripts", headers=auth_headers, params={"limit": 0})
    assert response.status_code == 422


async def test_list_transcripts_ids_usable_for_playback(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
) -> None:
    """列表返回的 id 必须能直接拿去 playback，否则客户端点击会 404。"""
    audio_id = await _seed(audio_repo, stt_repo, offset_minutes=0, texts=["甲", "乙"])

    items = (await client.get("/v1/transcripts", headers=auth_headers)).json()["items"]
    assert len(items) == 2

    for item in items:
        ref = await client.get(
            f"/v1/transcripts/{item['id']}/playback", headers=auth_headers
        )
        assert ref.status_code == 200, ref.text
        assert ref.json()["audioSourceId"] == audio_id
        assert ref.json()["offsetMs"] == item["audioStartOffset"]


async def test_list_audio_sources_includes_status(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
) -> None:
    pending = await audio_repo.create(
        user_id=1, absolute_start=BASE, absolute_end=BASE + timedelta(minutes=1), metadata={}
    )
    ready = await _seed(audio_repo, stt_repo, offset_minutes=5, texts=["只有一句"])

    response = await client.get("/v1/audio-sources", headers=auth_headers)

    assert response.status_code == 200
    items = response.json()["items"]
    by_id = {i["id"]: i for i in items}
    assert by_id[pending.id]["status"] == "pending"
    assert by_id[ready]["status"] == "ready"
    assert by_id[ready]["sizeBytes"] == 10


async def test_list_audio_sources_pagination(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
) -> None:
    for i in range(3):
        await audio_repo.create(
            user_id=1,
            absolute_start=BASE + timedelta(minutes=i * 5),
            absolute_end=BASE + timedelta(minutes=i * 5 + 1),
            metadata={},
        )

    first = await client.get("/v1/audio-sources", headers=auth_headers, params={"limit": 2})
    body = first.json()
    assert len(body["items"]) == 2
    assert body["nextCursor"] is not None

    second = await client.get(
        "/v1/audio-sources",
        headers=auth_headers,
        params={"limit": 2, "cursor": body["nextCursor"]},
    )
    assert len(second.json()["items"]) == 1
    assert second.json()["nextCursor"] is None

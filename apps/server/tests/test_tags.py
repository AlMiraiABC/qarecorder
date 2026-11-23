"""标签 CRUD 与「标签 → 那句话」的解析。

方案 A：标签时间落在哪条转写区间内，就命中哪条。
落在静音段（无人认领）时退一步给时间上最近的一条——只给一条，不是整段录音。
这两条规则是本文件的核心，也是最容易被实现成「返回整个音频源」的地方。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest
from httpx import ASGITransport, AsyncClient

from qarecorder.config import Settings
from qarecorder.main import Resources, create_app
from qarecorder.repositories import (
    InMemoryAudioSourceRepo,
    InMemorySttTextRepo,
    InMemoryTagRepo,
    drafts_to_rows,
)
from qarecorder.transcribe import SttDraft

BASE = datetime(2026, 11, 23, 1, 0, tzinfo=UTC)


async def _seed(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    *,
    texts: list[str],
    start: datetime = BASE,
) -> int:
    """每句间隔 3 秒、时长 1 秒：区间之间留 2 秒静音，便于构造「落在静音段」的标签。"""
    row = await audio_repo.create(
        user_id=1, absolute_start=start, absolute_end=start + timedelta(minutes=10), metadata={}
    )
    await audio_repo.mark_ready(
        audio_id=row.id, path=f"1/{row.id}/audio", size_bytes=10, sha256="0" * 64
    )
    await stt_repo.replace_for_audio(
        user_id=1,
        audio_source_id=row.id,
        rows=drafts_to_rows(
            [
                SttDraft(text=t, audio_start_ms=i * 3000, audio_end_ms=i * 3000 + 1000)
                for i, t in enumerate(texts)
            ],
            audio_absolute_start=start,
        ),
    )
    return row.id


@pytest.fixture
def tag_repo() -> InMemoryTagRepo:
    return InMemoryTagRepo()


@pytest.fixture
def tag_resources(resources: Resources, tag_repo: InMemoryTagRepo) -> Resources:
    resources.tags = tag_repo
    return resources


@pytest.fixture
async def tag_client(settings: Settings, tag_resources: Resources) -> AsyncIterator[AsyncClient]:
    app = create_app(settings, resources=tag_resources)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client


async def test_create_list_update_delete(
    tag_client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
) -> None:
    audio_id = await _seed(audio_repo, stt_repo, texts=["定了预算"])
    created = await tag_client.post(
        "/v1/tags",
        headers=auth_headers,
        json={
            "name": "定了预算",
            "absoluteDateTime": "2026-11-23T01:00:09.500Z",
            "description": "30 万左右",
            "audioSourceId": audio_id,
            "audioOffset": 9500,
        },
    )
    assert created.status_code == 201, created.text
    tag = created.json()
    assert tag["name"] == "定了预算"
    assert tag["audioOffset"] == 9500

    listed = await tag_client.get("/v1/tags", headers=auth_headers)
    assert [t["name"] for t in listed.json()["items"]] == ["定了预算"]

    updated = await tag_client.patch(
        f"/v1/tags/{tag['id']}",
        headers=auth_headers,
        json={"name": "预算确认", "absoluteDateTime": "2026-11-23T01:00:09.500Z"},
    )
    assert updated.status_code == 200
    assert updated.json()["name"] == "预算确认"

    deleted = await tag_client.delete(f"/v1/tags/{tag['id']}", headers=auth_headers)
    assert deleted.status_code == 204

    missing = await tag_client.delete(f"/v1/tags/{tag['id']}", headers=auth_headers)
    assert missing.status_code == 404


async def test_offset_without_audio_source_is_rejected(
    tag_client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    response = await tag_client.post(
        "/v1/tags",
        headers=auth_headers,
        json={"name": "x", "absoluteDateTime": "2026-11-23T01:00:00Z", "audioOffset": 100},
    )

    assert response.status_code == 400


async def test_create_tag_rejects_foreign_audio_source(
    tag_client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    """别让 audioSourceId 变成跨租户写入口：不存在的 id 一律拒绝。"""
    response = await tag_client.post(
        "/v1/tags",
        headers=auth_headers,
        json={
            "name": "别人的录音",
            "absoluteDateTime": "2026-11-23T01:00:00Z",
            "audioSourceId": 999,
        },
    )

    assert response.status_code == 400
    assert "audioSourceId" in response.json()["detail"]


async def test_update_tag_rejects_foreign_audio_source(
    tag_client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
) -> None:
    audio_id = await _seed(audio_repo, stt_repo, texts=["第一句"])
    created = await tag_client.post(
        "/v1/tags",
        headers=auth_headers,
        json={"name": "改名", "absoluteDateTime": "2026-11-23T01:00:00Z"},
    )
    tag_id = created.json()["id"]

    ok = await tag_client.patch(
        f"/v1/tags/{tag_id}",
        headers=auth_headers,
        json={
            "name": "改名",
            "absoluteDateTime": "2026-11-23T01:00:00Z",
            "audioSourceId": audio_id,
        },
    )
    assert ok.status_code == 200

    rejected = await tag_client.patch(
        f"/v1/tags/{tag_id}",
        headers=auth_headers,
        json={
            "name": "改名",
            "absoluteDateTime": "2026-11-23T01:00:00Z",
            "audioSourceId": 999,
        },
    )
    assert rejected.status_code == 400


async def test_tags_501_without_repo(client: AsyncClient, auth_headers: dict[str, str]) -> None:
    response = await client.get("/v1/tags", headers=auth_headers)

    assert response.status_code == 501


async def test_tag_resolves_to_covering_sentence(
    tag_client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
) -> None:
    audio_id = await _seed(audio_repo, stt_repo, texts=["第一句", "预算三十万", "第三句"])
    # 第二句在 01:00:03 ~ 01:00:04，标签落在它中间
    created = await tag_client.post(
        "/v1/tags",
        headers=auth_headers,
        json={
            "name": "预算",
            "absoluteDateTime": "2026-11-23T01:00:03.500Z",
            "audioSourceId": audio_id,
        },
    )
    tag_id = created.json()["id"]

    response = await tag_client.get(
        f"/v1/transcripts?tagId={tag_id}", headers=auth_headers
    )

    assert response.status_code == 200, response.text
    items = response.json()["items"]
    assert [i["text"] for i in items] == ["预算三十万"]


async def test_tag_in_silence_falls_back_to_nearest(
    tag_client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
) -> None:
    audio_id = await _seed(audio_repo, stt_repo, texts=["第一句", "第二句"])
    # 第二句结束于 01:00:04，标签在 01:00:04.500 的静音里
    created = await tag_client.post(
        "/v1/tags",
        headers=auth_headers,
        json={
            "name": "停顿",
            "absoluteDateTime": "2026-11-23T01:00:04.500Z",
            "audioSourceId": audio_id,
        },
    )
    tag_id = created.json()["id"]

    response = await tag_client.get(f"/v1/transcripts?tagId={tag_id}", headers=auth_headers)

    items = response.json()["items"]
    # 只给最近的一条，不能把整个音频源的转写全吐出来
    assert len(items) == 1
    assert items[0]["text"] == "第二句"


async def test_tag_without_any_transcript_returns_empty(
    tag_client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    created = await tag_client.post(
        "/v1/tags",
        headers=auth_headers,
        json={"name": "空", "absoluteDateTime": "2026-11-23T05:00:00Z"},
    )
    tag_id = created.json()["id"]

    response = await tag_client.get(f"/v1/transcripts?tagId={tag_id}", headers=auth_headers)

    assert response.status_code == 200
    assert response.json()["items"] == []


async def test_unknown_tag_returns_404(
    tag_client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    response = await tag_client.get("/v1/transcripts?tagId=999", headers=auth_headers)

    assert response.status_code == 404


async def test_tag_is_scoped_to_owner(
    tag_client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    tag_repo: InMemoryTagRepo,
) -> None:
    await _seed(audio_repo, stt_repo, texts=["别人的记录"])
    foreign = await tag_repo.create(
        user_id=2, name="别人的标签", absolute_datetime=BASE + timedelta(seconds=1)
    )

    listed = await tag_client.get("/v1/tags", headers=auth_headers)
    resolved = await tag_client.get(
        f"/v1/transcripts?tagId={foreign.id}", headers=auth_headers
    )

    assert listed.json()["items"] == []
    assert resolved.status_code == 404

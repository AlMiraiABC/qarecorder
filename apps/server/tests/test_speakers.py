"""说话人管理与合并。

合并是最需要保护的操作：它会删掉一个说话人、把所有转写改归属，且不可撤销。
所以这里重点验证「合并后源说话人真的没了、转写真的转过去了、样本没丢」，
而不只是接口返回 200。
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
    InMemorySpeakerRepo,
    InMemorySttTextRepo,
    drafts_to_rows,
)
from qarecorder.transcribe import SttDraft

BASE = datetime(2026, 11, 23, 1, 0, tzinfo=UTC)


async def _seed(
    audio_repo: InMemoryAudioSourceRepo, stt_repo: InMemorySttTextRepo, texts: list[str]
) -> int:
    row = await audio_repo.create(
        user_id=1, absolute_start=BASE, absolute_end=BASE + timedelta(minutes=5), metadata={}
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
            audio_absolute_start=BASE,
        ),
    )
    return row.id


@pytest.fixture
def speaker_resources(
    resources: Resources, stt_repo: InMemorySttTextRepo
) -> Resources:
    resources.speakers = InMemorySpeakerRepo(stt_repo)
    return resources


@pytest.fixture
async def speaker_client(
    settings: Settings, speaker_resources: Resources
) -> AsyncIterator[AsyncClient]:
    app = create_app(settings, resources=speaker_resources)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client


async def test_create_rename_and_list(speaker_client: AsyncClient, auth_headers: dict[str, str]) -> None:
    created = await speaker_client.post(
        "/v1/speakers", headers=auth_headers, json={"name": "张三"}
    )
    assert created.status_code == 201, created.text
    speaker = created.json()
    assert speaker["name"] == "张三"
    assert speaker["isPlaceholder"] is False
    # 声纹要等 M2 提取，现在必须是 false 而不是假装有
    assert speaker["hasVoiceprint"] is False

    renamed = await speaker_client.patch(
        f"/v1/speakers/{speaker['id']}", headers=auth_headers, json={"name": "张三丰"}
    )
    assert renamed.status_code == 200
    assert renamed.json()["name"] == "张三丰"

    listed = await speaker_client.get("/v1/speakers", headers=auth_headers)
    assert [s["name"] for s in listed.json()["items"]] == ["张三丰"]


async def test_placeholder_filter(
    speaker_client: AsyncClient, auth_headers: dict[str, str], speaker_resources: Resources
) -> None:
    repo = speaker_resources.speakers
    await repo.create(user_id=1, name="spk0", voiceprint_ref=None, is_placeholder=True)
    await repo.create(user_id=1, name="李四", voiceprint_ref=None, is_placeholder=False)

    only_placeholder = await speaker_client.get(
        "/v1/speakers?placeholder=true", headers=auth_headers
    )
    everything = await speaker_client.get("/v1/speakers", headers=auth_headers)

    assert [s["name"] for s in only_placeholder.json()["items"]] == ["spk0"]
    assert len(everything.json()["items"]) == 2


async def test_rename_promotes_placeholder(
    speaker_client: AsyncClient, auth_headers: dict[str, str], speaker_resources: Resources
) -> None:
    repo = speaker_resources.speakers
    placeholder = await repo.create(
        user_id=1, name="spk1", voiceprint_ref=None, is_placeholder=True
    )

    await speaker_client.patch(
        f"/v1/speakers/{placeholder.id}", headers=auth_headers, json={"name": "王五"}
    )

    remaining = await speaker_client.get("/v1/speakers?placeholder=true", headers=auth_headers)
    assert remaining.json()["items"] == []


async def test_merge_moves_transcripts_and_deletes_source(
    speaker_client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    speaker_resources: Resources,
) -> None:
    await _seed(audio_repo, stt_repo, ["第一句", "第二句", "第三句"])
    repo = speaker_resources.speakers
    target = await repo.create(user_id=1, name="张三", voiceprint_ref=None, is_placeholder=False)
    source = await repo.create(user_id=1, name="spk0", voiceprint_ref=None, is_placeholder=True)

    # 前两句归 source，第三句归 target
    items, _ = await stt_repo.list_transcripts(user_id=1)
    assert len(items) == 3
    await _force_speaker(stt_repo, items[0].id, source.id)
    await _force_speaker(stt_repo, items[1].id, source.id)
    await _force_speaker(stt_repo, items[2].id, target.id)

    response = await speaker_client.post(
        f"/v1/speakers/{target.id}/merge",
        headers=auth_headers,
        json={"sourceSpeakerId": source.id},
    )

    assert response.status_code == 200, response.text
    assert response.json()["movedTranscripts"] == 2

    after, _ = await stt_repo.list_transcripts(user_id=1)
    assert [i.speaker_id for i in after] == [target.id, target.id, target.id]
    # 源说话人必须真的没了，不能留空壳
    assert await repo.get(user_id=1, speaker_id=source.id) is None


async def test_merge_moves_samples_without_duplicating(
    speaker_client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    speaker_resources: Resources,
) -> None:
    await _seed(audio_repo, stt_repo, ["第一句", "第二句"])
    items, _ = await stt_repo.list_transcripts(user_id=1)
    repo = speaker_resources.speakers
    target = await repo.create(user_id=1, name="张三", voiceprint_ref=None, is_placeholder=False)
    source = await repo.create(user_id=1, name="spk0", voiceprint_ref=None, is_placeholder=True)

    # 两边共有第一条样本：合并时不能因为主键冲突而失败
    await repo.add_sample(user_id=1, speaker_id=target.id, stt_text_id=items[0].id)
    await repo.add_sample(user_id=1, speaker_id=source.id, stt_text_id=items[0].id)
    await repo.add_sample(user_id=1, speaker_id=source.id, stt_text_id=items[1].id)

    response = await speaker_client.post(
        f"/v1/speakers/{target.id}/merge",
        headers=auth_headers,
        json={"sourceSpeakerId": source.id},
    )
    assert response.status_code == 200, response.text

    samples = await speaker_client.get(
        f"/v1/speakers/{target.id}/samples", headers=auth_headers
    )
    ids = [s["id"] for s in samples.json()["items"]]
    assert ids == sorted({items[0].id, items[1].id})


async def test_merge_into_self_is_rejected(
    speaker_client: AsyncClient, auth_headers: dict[str, str], speaker_resources: Resources
) -> None:
    repo = speaker_resources.speakers
    speaker = await repo.create(
        user_id=1, name="张三", voiceprint_ref=None, is_placeholder=False
    )

    response = await speaker_client.post(
        f"/v1/speakers/{speaker.id}/merge",
        headers=auth_headers,
        json={"sourceSpeakerId": speaker.id},
    )

    assert response.status_code == 400


async def test_merge_missing_source_returns_404(
    speaker_client: AsyncClient, auth_headers: dict[str, str], speaker_resources: Resources
) -> None:
    repo = speaker_resources.speakers
    target = await repo.create(
        user_id=1, name="张三", voiceprint_ref=None, is_placeholder=False
    )

    response = await speaker_client.post(
        f"/v1/speakers/{target.id}/merge",
        headers=auth_headers,
        json={"sourceSpeakerId": 999},
    )

    assert response.status_code == 404


async def test_delete_clears_transcript_speaker(
    speaker_client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    speaker_resources: Resources,
) -> None:
    await _seed(audio_repo, stt_repo, ["第一句"])
    items, _ = await stt_repo.list_transcripts(user_id=1)
    repo = speaker_resources.speakers
    speaker = await repo.create(
        user_id=1, name="张三", voiceprint_ref=None, is_placeholder=False
    )
    await _force_speaker(stt_repo, items[0].id, speaker.id)

    response = await speaker_client.delete(
        f"/v1/speakers/{speaker.id}", headers=auth_headers
    )

    assert response.status_code == 204
    after, _ = await stt_repo.list_transcripts(user_id=1)
    # 等价于 PG 的 ON DELETE SET NULL：转写还在，归属清空
    assert after[0].speaker_id is None


async def test_speakers_are_per_user(
    speaker_client: AsyncClient, auth_headers: dict[str, str], speaker_resources: Resources
) -> None:
    await speaker_resources.speakers.create(
        user_id=2, name="别人的", voiceprint_ref=None, is_placeholder=False
    )

    listed = await speaker_client.get("/v1/speakers", headers=auth_headers)

    assert listed.json()["items"] == []


async def test_speakers_501_without_repo(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    response = await client.get("/v1/speakers", headers=auth_headers)

    assert response.status_code == 501


async def _force_speaker(
    stt_repo: InMemorySttTextRepo, stt_id: int, speaker_id: int | None
) -> None:
    """内存仓储没有「直接设置单条归属」的接口，测试里绕一下。"""
    item = stt_repo._items[stt_id]
    from dataclasses import replace

    stt_repo._items[stt_id] = replace(item, speaker_id=speaker_id)

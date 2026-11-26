"""回放定位与 Range 下载。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from httpx import AsyncClient

from qarecorder.main import Resources
from qarecorder.repositories import (
    InMemoryAudioSourceRepo,
    InMemorySttTextRepo,
    InMemoryTranscriptionJobRepo,
    drafts_to_rows,
)
from qarecorder.storage import InMemoryStore
from qarecorder.transcribe import SttDraft

BASE = datetime(2026, 11, 23, 1, 0, tzinfo=UTC)
PAYLOAD = bytes(range(64))  # 64 字节，便于核对切片


async def test_transcription_job_status_and_ownership(
    client: AsyncClient, auth_headers: dict[str, str], jobs: InMemoryTranscriptionJobRepo
) -> None:
    job = await jobs.enqueue(user_id=1, audio_source_id=10)
    other = await jobs.enqueue(user_id=2, audio_source_id=20)

    async def status() -> dict[str, Any]:
        response = await client.get(f"/v1/transcription-jobs/{job.id}", headers=auth_headers)
        assert response.status_code == 200
        return response.json()

    assert await status() == {
        "id": job.id, "audioSourceId": 10, "status": "pending", "attempts": 0, "lastError": None,
    }
    await jobs.claim_next()
    assert (await status())["status"] == "running"
    await jobs.mark_retry(job_id=job.id, error="model unavailable", max_attempts=1)
    assert (await status())["status"] == "failed"
    assert (await status())["lastError"] == "model unavailable"
    await jobs.mark_done(job_id=job.id)
    assert (await status())["status"] == "done"

    assert (await client.get(f"/v1/transcription-jobs/{other.id}", headers=auth_headers)).status_code == 404
    assert (await client.get("/v1/transcription-jobs/999", headers=auth_headers)).status_code == 404
    assert (await client.get(f"/v1/transcription-jobs/{job.id}")).status_code == 401


def _dummy_store() -> InMemoryStore:
    """只验证文本修改的用例不需要真实音频内容。"""
    return InMemoryStore()


async def _ready_audio(
    audio_repo: InMemoryAudioSourceRepo,
    store: InMemoryStore,
    metadata: dict[str, Any] | None = None,
) -> int:
    row = await audio_repo.create(
        user_id=1,
        absolute_start=BASE,
        absolute_end=BASE + timedelta(minutes=1),
        metadata=metadata or {},
    )
    key = f"1/{row.id}/audio"
    await audio_repo.mark_ready(
        audio_id=row.id, path=key, size_bytes=len(PAYLOAD), sha256="0" * 64
    )
    store.objects[key] = PAYLOAD
    return row.id


async def _seed_transcript(
    stt_repo: InMemorySttTextRepo, audio_id: int, offset_ms: int = 1500
) -> int:
    await stt_repo.replace_for_audio(
        user_id=1,
        audio_source_id=audio_id,
        rows=drafts_to_rows(
            [SttDraft(text="一句话", audio_start_ms=offset_ms, audio_end_ms=offset_ms + 800)],
            audio_absolute_start=BASE,
        ),
    )
    target = await stt_repo.get_item(user_id=1, stt_id=1)
    assert target is not None
    return target.id


# ------------------------------------------------------------------ playback


async def test_playback_returns_offset_and_absolute_time(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    store: InMemoryStore,
) -> None:
    audio_id = await _ready_audio(audio_repo, store)
    stt_id = await _seed_transcript(stt_repo, audio_id)

    response = await client.get(f"/v1/transcripts/{stt_id}/playback", headers=auth_headers)

    assert response.status_code == 200
    body = response.json()
    assert body["audioSourceId"] == audio_id
    assert body["offsetMs"] == 1500
    assert body["absoluteTime"].startswith("2026-11-23T01:00:01.500")


async def test_playback_missing_transcript_returns_404(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    response = await client.get("/v1/transcripts/999/playback", headers=auth_headers)

    assert response.status_code == 404
    assert response.headers["content-type"].startswith("application/problem+json")


async def test_playback_requires_auth(client: AsyncClient) -> None:
    assert (await client.get("/v1/transcripts/1/playback")).status_code == 401


# ------------------------------------------------------------------- content


async def test_content_full_body(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    store: InMemoryStore,
) -> None:
    audio_id = await _ready_audio(audio_repo, store)

    response = await client.get(f"/v1/audio-sources/{audio_id}/content", headers=auth_headers)

    assert response.status_code == 200
    assert response.content == PAYLOAD
    assert response.headers["accept-ranges"] == "bytes"


async def test_content_range_request(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    store: InMemoryStore,
) -> None:
    audio_id = await _ready_audio(audio_repo, store)

    response = await client.get(
        f"/v1/audio-sources/{audio_id}/content",
        headers={**auth_headers, "Range": "bytes=10-19"},
    )

    assert response.status_code == 206
    assert response.content == PAYLOAD[10:20]
    assert response.headers["content-range"] == "bytes 10-19/64"


async def test_content_suffix_range(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    store: InMemoryStore,
) -> None:
    audio_id = await _ready_audio(audio_repo, store)

    response = await client.get(
        f"/v1/audio-sources/{audio_id}/content",
        headers={**auth_headers, "Range": "bytes=-8"},
    )

    assert response.status_code == 206
    assert response.content == PAYLOAD[-8:]


async def test_content_open_ended_range(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    store: InMemoryStore,
) -> None:
    audio_id = await _ready_audio(audio_repo, store)

    response = await client.get(
        f"/v1/audio-sources/{audio_id}/content",
        headers={**auth_headers, "Range": "bytes=60-"},
    )

    assert response.status_code == 206
    assert response.content == PAYLOAD[60:]


async def test_content_range_beyond_size_returns_416(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    store: InMemoryStore,
) -> None:
    audio_id = await _ready_audio(audio_repo, store)

    response = await client.get(
        f"/v1/audio-sources/{audio_id}/content",
        headers={**auth_headers, "Range": "bytes=100-200"},
    )

    assert response.status_code == 416
    assert response.headers["content-range"] == "bytes */64"


@pytest.mark.parametrize("bad_range", ["items=0-1", "bytes=abc-def", "bytes=1-2,3-4", "bytes=-0"])
async def test_content_malformed_range_returns_416(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    store: InMemoryStore,
    bad_range: str,
) -> None:
    audio_id = await _ready_audio(audio_repo, store)

    response = await client.get(
        f"/v1/audio-sources/{audio_id}/content",
        headers={**auth_headers, "Range": bad_range},
    )

    assert response.status_code == 416


@pytest.mark.parametrize(
    ("file_name", "expected"),
    [
        ("meeting.wav", "audio/wav"),
        ("rec.MP3", "audio/mpeg"),
        ("voice.m4a", "audio/mp4"),
        ("clip.opus", "audio/ogg"),
        ("mystery.xyz", "application/octet-stream"),
    ],
)
async def test_content_media_type_follows_file_name(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    store: InMemoryStore,
    file_name: str,
    expected: str,
) -> None:
    """浏览器靠 Content-Type 决定能不能把这个响应塞进 <audio>。"""
    audio_id = await _ready_audio(audio_repo, store, {"fileName": file_name})

    full = await client.get(f"/v1/audio-sources/{audio_id}/content", headers=auth_headers)
    partial = await client.get(
        f"/v1/audio-sources/{audio_id}/content",
        headers={**auth_headers, "Range": "bytes=0-9"},
    )

    assert full.headers["content-type"] == expected
    assert partial.headers["content-type"] == expected


async def test_content_media_type_defaults_without_file_name(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    store: InMemoryStore,
) -> None:
    audio_id = await _ready_audio(audio_repo, store)

    response = await client.get(f"/v1/audio-sources/{audio_id}/content", headers=auth_headers)

    assert response.headers["content-type"] == "application/octet-stream"


async def test_content_rejects_pending_source(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
) -> None:
    row = await audio_repo.create(
        user_id=1, absolute_start=BASE, absolute_end=BASE + timedelta(minutes=1), metadata={}
    )

    response = await client.get(
        f"/v1/audio-sources/{row.id}/content", headers=auth_headers
    )

    assert response.status_code == 409


async def test_content_missing_source_returns_404(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    response = await client.get("/v1/audio-sources/999/content", headers=auth_headers)

    assert response.status_code == 404


# --------------------------------------------------------------------- patch


async def test_get_transcript_detail(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
) -> None:
    audio_id = await _ready_audio(audio_repo, store=_dummy_store())
    stt_id = await _seed_transcript(stt_repo, audio_id)

    detail = await client.get(f"/v1/transcripts/{stt_id}", headers=auth_headers)
    assert detail.status_code == 200, detail.text

    listed = await client.get("/v1/transcripts", headers=auth_headers)
    assert detail.json() == listed.json()["items"][0]


async def test_get_transcript_detail_404(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    response = await client.get("/v1/transcripts/999", headers=auth_headers)
    assert response.status_code == 404
    assert response.headers["content-type"].startswith("application/problem+json")


async def test_patch_rejects_foreign_speaker(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    resources: Resources,
) -> None:
    """把自己的转写挂到别人的说话人上，会污染对方人员库且跨租户联动。"""
    from qarecorder.repositories import InMemorySpeakerRepo

    resources.speakers = InMemorySpeakerRepo()
    audio_id = await _ready_audio(audio_repo, store=_dummy_store())
    stt_id = await _seed_transcript(stt_repo, audio_id)

    response = await client.patch(
        f"/v1/transcripts/{stt_id}", headers=auth_headers, json={"speakerId": 999}
    )

    assert response.status_code == 400
    assert "speakerId" in response.json()["detail"]

    item = await stt_repo.get_item(user_id=1, stt_id=stt_id)
    assert item is not None and item.speaker_id is None


async def test_patch_accepts_own_speaker(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    resources: Resources,
) -> None:
    from qarecorder.repositories import InMemorySpeakerRepo

    speakers = InMemorySpeakerRepo()
    resources.speakers = speakers
    speaker = await speakers.create(
        user_id=1, name="张三", is_placeholder=False, voiceprint_ref=None
    )
    audio_id = await _ready_audio(audio_repo, store=_dummy_store())
    stt_id = await _seed_transcript(stt_repo, audio_id)

    response = await client.patch(
        f"/v1/transcripts/{stt_id}", headers=auth_headers, json={"speakerId": speaker.id}
    )

    assert response.status_code == 200, response.text
    assert response.json()["speakerId"] == speaker.id


async def test_patch_updates_text(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
) -> None:
    audio_id = await _ready_audio(audio_repo, store=_dummy_store())
    stt_id = await _seed_transcript(stt_repo, audio_id)

    response = await client.patch(
        f"/v1/transcripts/{stt_id}", headers=auth_headers, json={"text": "改过的文本"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "改过的文本"
    # 时间与偏移不能因为改文本而变化
    assert body["audioStartOffset"] == 1500
    assert body["absoluteStartDateTime"].startswith("2026-11-23T01:00:01.500")


async def test_patch_persists_and_shows_in_list(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
) -> None:
    audio_id = await _ready_audio(audio_repo, store=_dummy_store())
    stt_id = await _seed_transcript(stt_repo, audio_id)

    await client.patch(f"/v1/transcripts/{stt_id}", headers=auth_headers, json={"text": "新文本"})

    items = (await client.get("/v1/transcripts", headers=auth_headers)).json()["items"]
    assert [i["text"] for i in items] == ["新文本"]


async def test_patch_rejects_empty_body(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
) -> None:
    audio_id = await _ready_audio(audio_repo, store=_dummy_store())
    stt_id = await _seed_transcript(stt_repo, audio_id)

    response = await client.patch(f"/v1/transcripts/{stt_id}", headers=auth_headers, json={})

    assert response.status_code == 400


async def test_patch_missing_returns_404(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    response = await client.patch(
        "/v1/transcripts/999", headers=auth_headers, json={"text": "x"}
    )
    assert response.status_code == 404


async def test_patch_rejects_empty_text(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
) -> None:
    audio_id = await _ready_audio(audio_repo, store=_dummy_store())
    stt_id = await _seed_transcript(stt_repo, audio_id)

    response = await client.patch(
        f"/v1/transcripts/{stt_id}", headers=auth_headers, json={"text": ""}
    )
    assert response.status_code == 422

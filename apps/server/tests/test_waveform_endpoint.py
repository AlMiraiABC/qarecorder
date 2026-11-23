"""波形端点：桶数、缓存、错误路径。"""

from __future__ import annotations

import math
import wave
from datetime import UTC, datetime, timedelta
from io import BytesIO

import numpy as np
from httpx import AsyncClient

from qarecorder.repositories import InMemoryAudioSourceRepo
from qarecorder.storage import InMemoryStore

BASE = datetime(2026, 11, 23, 1, 0, tzinfo=UTC)
SR = 16_000


def make_wav(seconds: float = 2.0) -> bytes:
    t = np.arange(int(SR * seconds)) / SR
    pcm = (0.5 * np.sin(2 * math.pi * 440 * t)).astype(np.float32)
    buf = BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((pcm * 32767).astype(np.int16).tobytes())
    return buf.getvalue()


async def _ready(
    audio_repo: InMemoryAudioSourceRepo, store: InMemoryStore, data: bytes
) -> int:
    row = await audio_repo.create(
        user_id=1, absolute_start=BASE, absolute_end=BASE + timedelta(minutes=1), metadata={}
    )
    key = f"1/{row.id}/audio"
    await audio_repo.mark_ready(
        audio_id=row.id, path=key, size_bytes=len(data), sha256="0" * 64
    )
    store.objects[key] = data
    return row.id


async def test_waveform_returns_requested_buckets(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    store: InMemoryStore,
) -> None:
    audio_id = await _ready(audio_repo, store, make_wav())

    response = await client.get(
        f"/v1/audio-sources/{audio_id}/waveform",
        headers=auth_headers,
        params={"buckets": 100},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["audioSourceId"] == audio_id
    assert body["buckets"] == 100
    assert len(body["peaks"]) == 100
    assert len(body["rms"]) == 100
    assert 1900 <= body["durationMs"] <= 2100
    assert max(body["peaks"]) == 1.0  # 归一化后最大值应为 1


async def test_waveform_default_buckets(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    store: InMemoryStore,
) -> None:
    audio_id = await _ready(audio_repo, store, make_wav())

    body = (await client.get(
        f"/v1/audio-sources/{audio_id}/waveform", headers=auth_headers
    )).json()

    assert body["buckets"] == 400


async def test_waveform_caches_envelope(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    store: InMemoryStore,
) -> None:
    audio_id = await _ready(audio_repo, store, make_wav())

    await client.get(
        f"/v1/audio-sources/{audio_id}/waveform", headers=auth_headers, params={"buckets": 50}
    )

    assert f"waveforms/{audio_id}.json" in store.objects


async def test_waveform_reuses_cache_for_other_bucket_counts(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    store: InMemoryStore,
) -> None:
    audio_id = await _ready(audio_repo, store, make_wav())

    first = await client.get(
        f"/v1/audio-sources/{audio_id}/waveform", headers=auth_headers, params={"buckets": 50}
    )
    cached_blob = store.objects[f"waveforms/{audio_id}.json"]
    second = await client.get(
        f"/v1/audio-sources/{audio_id}/waveform", headers=auth_headers, params={"buckets": 120}
    )

    assert first.status_code == second.status_code == 200
    assert len(second.json()["peaks"]) == 120
    # 缓存内容不应被第二次请求改写
    assert store.objects[f"waveforms/{audio_id}.json"] is cached_blob


async def test_waveform_rejects_pending_source(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
) -> None:
    row = await audio_repo.create(
        user_id=1, absolute_start=BASE, absolute_end=BASE + timedelta(minutes=1), metadata={}
    )

    response = await client.get(
        f"/v1/audio-sources/{row.id}/waveform", headers=auth_headers
    )

    assert response.status_code == 409


async def test_waveform_missing_source_returns_404(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    response = await client.get(
        "/v1/audio-sources/999/waveform", headers=auth_headers
    )
    assert response.status_code == 404


async def test_waveform_rejects_out_of_range_buckets(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    store: InMemoryStore,
) -> None:
    audio_id = await _ready(audio_repo, store, make_wav())

    too_many = await client.get(
        f"/v1/audio-sources/{audio_id}/waveform", headers=auth_headers, params={"buckets": 5000}
    )
    zero = await client.get(
        f"/v1/audio-sources/{audio_id}/waveform", headers=auth_headers, params={"buckets": 0}
    )

    assert too_many.status_code == 422
    assert zero.status_code == 422

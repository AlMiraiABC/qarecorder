"""转写 worker：任务生命周期与失败重试。"""

from __future__ import annotations

import asyncio
import math
import wave
from datetime import UTC, datetime, timedelta
from io import BytesIO

import numpy as np
import pytest

from qarecorder.audio import EnergyVad
from qarecorder.repositories import (
    InMemoryAudioSourceRepo,
    InMemorySttTextRepo,
    InMemoryTranscriptionJobRepo,
)
from qarecorder.storage import InMemoryStore
from qarecorder.transcribe import FakeAsr, Utterance
from qarecorder.worker import TranscriptionWorker

SR = 16_000


def make_wav(seconds: float = 2.0) -> bytes:
    """前后静音、中间 1 秒正弦，便于能量 VAD 切出一个人声段。"""
    silence = np.zeros(int(SR * (seconds / 2)), dtype=np.float32)
    t = np.arange(int(SR * 1.0)) / SR
    tone = (0.5 * np.sin(2 * math.pi * 440 * t)).astype(np.float32)
    pcm = np.concatenate([silence, tone, silence])
    pcm16 = (pcm * 32767).astype(np.int16)

    buf = BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm16.tobytes())
    return buf.getvalue()


def build_worker(
    *,
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    jobs: InMemoryTranscriptionJobRepo,
    store: InMemoryStore,
    asr: FakeAsr,
    max_attempts: int = 3,
) -> TranscriptionWorker:
    return TranscriptionWorker(
        jobs=jobs,
        audio_repo=audio_repo,
        stt_repo=stt_repo,
        store=store,
        asr=asr,
        vad=EnergyVad(),
        max_attempts=max_attempts,
    )


async def _ready_source(
    audio_repo: InMemoryAudioSourceRepo, store: InMemoryStore, data: bytes
) -> int:
    start = datetime(2026, 11, 23, 1, 0, tzinfo=UTC)
    row = await audio_repo.create(
        user_id=1, absolute_start=start, absolute_end=start + timedelta(minutes=1), metadata={}
    )
    key = f"1/{row.id}/audio"
    await audio_repo.mark_ready(
        audio_id=row.id, path=key, size_bytes=len(data), sha256="0" * 64
    )
    store.objects[key] = data
    return row.id


async def test_run_once_returns_false_when_no_job(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    jobs: InMemoryTranscriptionJobRepo,
    store: InMemoryStore,
) -> None:
    worker = build_worker(
        audio_repo=audio_repo, stt_repo=stt_repo, jobs=jobs, store=store, asr=FakeAsr()
    )

    assert await worker.run_once() is False


async def test_successful_transcription_writes_rows(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    jobs: InMemoryTranscriptionJobRepo,
    store: InMemoryStore,
) -> None:
    audio_id = await _ready_source(audio_repo, store, make_wav())
    job = await jobs.enqueue(user_id=1, audio_source_id=audio_id)
    asr = FakeAsr([[Utterance(start_ms=0, end_ms=800, text="识别结果")]])
    worker = build_worker(
        audio_repo=audio_repo, stt_repo=stt_repo, jobs=jobs, store=store, asr=asr
    )

    assert await worker.run_once() is True

    rows = await stt_repo.list_for_audio(user_id=1, audio_source_id=audio_id)
    assert [r.text for r in rows] == ["识别结果"]
    finished = await jobs.get(job_id=job.id)
    assert finished is not None
    assert finished.status == "done"
    assert finished.attempts == 1


async def test_interrupted_job_is_reclaimed_without_duplicate_rows(
    audio_repo, stt_repo, jobs, store
):
    audio_id = await _ready_source(audio_repo, store, make_wav())
    job = await jobs.enqueue(user_id=1, audio_source_id=audio_id)
    asr = FakeAsr()
    worker = build_worker(
        audio_repo=audio_repo, stt_repo=stt_repo, jobs=jobs, store=store, asr=asr
    )
    async with jobs.claim() as claimed:
        assert claimed.id == job.id
        await worker._process(claimed)
    assert job.status == "running"
    assert await worker.run_once()
    rows = await stt_repo.list_for_audio(user_id=1, audio_source_id=audio_id)
    assert len(rows) == 1
    assert job.status == "done"
    assert job.attempts == 2


async def test_active_job_is_not_reclaimed(jobs):
    await jobs.enqueue(user_id=1, audio_source_id=99)
    async with jobs.claim() as first:
        assert first is not None
        async with jobs.claim() as second:
            assert second is None


async def test_cancelled_claim_releases_ownership(jobs):
    job = await jobs.enqueue(user_id=1, audio_source_id=99)
    started = asyncio.Event()

    async def interrupted():
        async with jobs.claim():
            started.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(interrupted())
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    async with jobs.claim() as recovered:
        assert recovered.id == job.id
        assert recovered.attempts == 2


async def test_worker_keeps_ownership_until_cancelled_processing_finishes(
    audio_repo, stt_repo, jobs, store, monkeypatch
):
    await jobs.enqueue(user_id=1, audio_source_id=99)
    worker = build_worker(
        audio_repo=audio_repo, stt_repo=stt_repo, jobs=jobs, store=store, asr=FakeAsr()
    )
    started = asyncio.Event()
    finish = asyncio.Event()

    async def process(job):
        started.set()
        await finish.wait()
        return 0

    monkeypatch.setattr(worker, "_process", process)
    task = asyncio.create_task(worker.run_once())
    await started.wait()
    task.cancel()
    await asyncio.sleep(0)
    async with jobs.claim() as competing:
        assert competing is None
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    async with jobs.claim() as recovered:
        assert recovered is not None


async def test_interrupted_job_stops_at_retry_limit(audio_repo, stt_repo, jobs, store):
    job = await jobs.enqueue(user_id=1, audio_source_id=99)
    for _ in range(3):
        async with jobs.claim():
            pass
    worker = build_worker(
        audio_repo=audio_repo, stt_repo=stt_repo, jobs=jobs, store=store, asr=FakeAsr()
    )
    await worker.run_once()
    assert job.status == "failed"
    assert "retry limit" in job.last_error


async def test_missing_audio_source_goes_back_to_pending(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    jobs: InMemoryTranscriptionJobRepo,
    store: InMemoryStore,
) -> None:
    job = await jobs.enqueue(user_id=1, audio_source_id=999)
    worker = build_worker(
        audio_repo=audio_repo, stt_repo=stt_repo, jobs=jobs, store=store, asr=FakeAsr()
    )

    await worker.run_once()

    after = await jobs.get(job_id=job.id)
    assert after is not None
    assert after.status == "pending"
    assert after.attempts == 1
    assert after.last_error and "不存在" in after.last_error


async def test_fails_after_max_attempts(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    jobs: InMemoryTranscriptionJobRepo,
    store: InMemoryStore,
) -> None:
    job = await jobs.enqueue(user_id=1, audio_source_id=999)
    worker = build_worker(
        audio_repo=audio_repo,
        stt_repo=stt_repo,
        jobs=jobs,
        store=store,
        asr=FakeAsr(),
        max_attempts=3,
    )

    for _ in range(3):
        await worker.run_once()

    after = await jobs.get(job_id=job.id)
    assert after is not None
    assert after.status == "failed"
    assert after.attempts == 3
    assert after.last_error


async def test_pending_source_without_path_is_rejected(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    jobs: InMemoryTranscriptionJobRepo,
    store: InMemoryStore,
) -> None:
    start = datetime(2026, 11, 23, 2, 0, tzinfo=UTC)
    row = await audio_repo.create(
        user_id=1, absolute_start=start, absolute_end=start + timedelta(minutes=1), metadata={}
    )
    job = await jobs.enqueue(user_id=1, audio_source_id=row.id)
    worker = build_worker(
        audio_repo=audio_repo, stt_repo=stt_repo, jobs=jobs, store=store, asr=FakeAsr()
    )

    await worker.run_once()

    after = await jobs.get(job_id=job.id)
    assert after is not None
    assert after.status == "pending"
    assert after.last_error and "pending" in after.last_error


async def test_missing_object_is_retried(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    jobs: InMemoryTranscriptionJobRepo,
    store: InMemoryStore,
) -> None:
    start = datetime(2026, 11, 23, 3, 0, tzinfo=UTC)
    row = await audio_repo.create(
        user_id=1, absolute_start=start, absolute_end=start + timedelta(minutes=1), metadata={}
    )
    await audio_repo.mark_ready(audio_id=row.id, path="gone/audio", size_bytes=1, sha256="0" * 64)
    job = await jobs.enqueue(user_id=1, audio_source_id=row.id)
    worker = build_worker(
        audio_repo=audio_repo, stt_repo=stt_repo, jobs=jobs, store=store, asr=FakeAsr()
    )

    await worker.run_once()

    after = await jobs.get(job_id=job.id)
    assert after is not None
    assert after.last_error and "对象存储" in after.last_error


async def test_offsets_are_absolute_after_transcription(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    jobs: InMemoryTranscriptionJobRepo,
    store: InMemoryStore,
) -> None:
    audio_id = await _ready_source(audio_repo, store, make_wav())
    await jobs.enqueue(user_id=1, audio_source_id=audio_id)
    asr = FakeAsr([[Utterance(start_ms=100, end_ms=900, text="有时间")]])
    worker = build_worker(
        audio_repo=audio_repo, stt_repo=stt_repo, jobs=jobs, store=store, asr=asr
    )

    await worker.run_once()

    rows = await stt_repo.list_for_audio(user_id=1, audio_source_id=audio_id)
    assert len(rows) == 1
    base = datetime(2026, 11, 23, 1, 0, tzinfo=UTC)
    assert rows[0].absolute_start > base
    assert rows[0].audio_end_offset > rows[0].audio_start_offset

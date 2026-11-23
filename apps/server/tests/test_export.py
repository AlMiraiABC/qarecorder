"""导出：zip 内容、字幕时间轴、异步状态机、下载。

字幕用音频内偏移是这里最容易错的地方：用绝对时间会让字幕播放器整体错位，
所以单独断言时间码。
"""

from __future__ import annotations

import io
import json
import zipfile
from datetime import UTC, datetime, timedelta

import pytest
from httpx import AsyncClient

from qarecorder.export import ExportWorker, build_srt, build_vtt
from qarecorder.repositories import (
    InMemoryAsyncJobRepo,
    InMemoryAudioSourceRepo,
    InMemorySttTextRepo,
    drafts_to_rows,
)
from qarecorder.storage import InMemoryStore
from qarecorder.transcribe import SttDraft

BASE = datetime(2026, 11, 23, 1, 0, tzinfo=UTC)


async def _seed(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    store: InMemoryStore,
    *,
    start: datetime = BASE,
    texts: tuple[str, ...] = ("预算三十万", "采购两周"),
    audio: bytes | None = b"wave-bytes",
) -> int:
    row = await audio_repo.create(
        user_id=1,
        absolute_start=start,
        absolute_end=start + timedelta(minutes=5),
        metadata={},
    )
    key = f"1/{row.id}/audio"
    await audio_repo.mark_ready(audio_id=row.id, path=key, size_bytes=10, sha256="0" * 64)
    if audio is not None:
        store.objects[key] = audio
    await stt_repo.replace_for_audio(
        user_id=1,
        audio_source_id=row.id,
        rows=drafts_to_rows(
            [
                SttDraft(
                    text=t,
                    audio_start_ms=760 + i * 4000,
                    audio_end_ms=3420 + i * 4000,
                    speaker_label="A" if i % 2 == 0 else "B",
                )
                for i, t in enumerate(texts)
            ],
            audio_absolute_start=start,
        ),
    )
    return row.id


def test_srt_uses_audio_relative_time() -> None:
    from qarecorder.repositories import TranscriptItem

    items = [
        TranscriptItem(
            id=1,
            audio_source_id=9,
            text="第一句",
            absolute_start=datetime(2026, 1, 1, 10, tzinfo=UTC),
            absolute_end=datetime(2026, 1, 1, 10, 0, 3, tzinfo=UTC),
            audio_start_offset=760,
            audio_end_offset=3420,
            speaker_id=None,
            speaker_label=None,
        )
    ]

    srt = build_srt(items)
    vtt = build_vtt(items)

    # 必须从音频起点算，不能出现 10:00:00 这样的绝对时间
    assert "00:00:00,760 --> 00:00:03,420" in srt
    assert "10:00" not in srt
    assert "00:00:00.760 --> 00:00:03.420" in vtt
    assert vtt.startswith("WEBVTT")


async def test_export_zip_contains_expected_files(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    store: InMemoryStore,
) -> None:
    audio_id = await _seed(audio_repo, stt_repo, store)
    worker = ExportWorker(
        jobs=InMemoryAsyncJobRepo(),
        audio_repo=audio_repo,
        stt_repo=stt_repo,
        store=store,
    )

    result = await worker.build(user_id=1, payload={"includeAudio": True})

    with zipfile.ZipFile(io.BytesIO(result.data)) as archive:
        names = set(archive.namelist())
        # M6 规定的三个必需文件
        assert "manifest.json" in names
        assert "transcripts.jsonl" in names
        assert "speakers.json" in names
        # 附加产物：按源分组的字幕与音频
        assert f"sources/{audio_id}/{audio_id}.srt" in names
        assert f"sources/{audio_id}/{audio_id}.vtt" in names
        assert f"audio/{audio_id}/{audio_id}.audio" in names

        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["sourceCount"] == 1
        assert manifest["transcriptCount"] == 2
        assert manifest["sources"][0]["audioFile"] == f"audio/{audio_id}/{audio_id}.audio"
        assert manifest["filter"]["includeAudio"] is True
        assert "audioStartOffset" in manifest["fields"], "字段含义要写进 manifest"

        lines = archive.read("transcripts.jsonl").decode("utf-8").strip().split("\n")
        assert len(lines) == 2, "一行一条，不能是 JSON 数组"
        first = json.loads(lines[0])
        assert first["text"] == "预算三十万"
        assert first["audioStartOffset"] == 760
        assert first["speakerLabel"] == "A"

        assert json.loads(archive.read("speakers.json")) == []


async def test_export_includes_speaker_snapshot(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    store: InMemoryStore,
) -> None:
    from qarecorder.repositories import InMemorySpeakerRepo

    speakers = InMemorySpeakerRepo()
    await speakers.create(user_id=1, name="张三", is_placeholder=False, voiceprint_ref=None)
    await speakers.create(user_id=1, name="说话人 2", is_placeholder=True, voiceprint_ref=None)
    await _seed(audio_repo, stt_repo, store)

    worker = ExportWorker(
        jobs=InMemoryAsyncJobRepo(),
        audio_repo=audio_repo,
        stt_repo=stt_repo,
        store=store,
        speakers=speakers,
    )
    result = await worker.build(user_id=1, payload={"includeAudio": False})

    with zipfile.ZipFile(io.BytesIO(result.data)) as archive:
        snapshot = json.loads(archive.read("speakers.json"))

    assert [s["name"] for s in snapshot] == ["张三", "说话人 2"]
    assert [s["isPlaceholder"] for s in snapshot] == [False, True]


async def test_export_reports_progress_per_source(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    store: InMemoryStore,
) -> None:
    await _seed(audio_repo, stt_repo, store)
    await _seed(audio_repo, stt_repo, store)
    seen: list[int] = []

    worker = ExportWorker(
        jobs=InMemoryAsyncJobRepo(),
        audio_repo=audio_repo,
        stt_repo=stt_repo,
        store=store,
    )

    async def record(value: int) -> None:
        seen.append(value)

    await worker.build(user_id=1, payload={"includeAudio": False}, on_progress=record)

    assert seen == sorted(seen), "进度必须单调递增"
    assert len(seen) == 2, "按已处理音频源数计量"
    assert seen[-1] <= 99


async def test_export_rejects_oversized_request(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    store: InMemoryStore,
) -> None:
    """超过上限要报错并提示分段，不能静默截断。"""
    from qarecorder.export import ExportTooLargeError

    await _seed(audio_repo, stt_repo, store)
    worker = ExportWorker(
        jobs=InMemoryAsyncJobRepo(),
        audio_repo=audio_repo,
        stt_repo=stt_repo,
        store=store,
        max_bytes=8,
    )

    with pytest.raises(ExportTooLargeError):
        await worker.build(user_id=1, payload={"includeAudio": True})


async def test_expiry_sweeper_deletes_artifact(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    store: InMemoryStore,
) -> None:
    """只写过期时间不删对象，等于承诺 7 天保留却永久留存。"""
    from qarecorder.export import ExportExpirySweeper

    await _seed(audio_repo, stt_repo, store)
    jobs = InMemoryAsyncJobRepo()
    job = await jobs.create(user_id=1, job_type="export", payload={"includeAudio": False})
    worker = ExportWorker(jobs=jobs, audio_repo=audio_repo, stt_repo=stt_repo, store=store)
    await worker.drain()

    done = await jobs.get(user_id=1, job_id=job.id)
    assert done is not None and done.result_path in store.objects

    # 把它改成已过期，扫一次
    done.expires_at = datetime.now(UTC) - timedelta(seconds=1)
    sweeper = ExportExpirySweeper(jobs=jobs, store=store)
    assert await sweeper.run_once() is True

    assert done.result_path not in store.objects, "过期后产物必须真的删掉"
    after = await jobs.get(user_id=1, job_id=job.id)
    assert after is not None and after.status == "expired"
    assert await sweeper.run_once() is False, "扫过的不再重复处理"


async def test_export_without_audio_skips_audio_files(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    store: InMemoryStore,
) -> None:
    audio_id = await _seed(audio_repo, stt_repo, store)
    worker = ExportWorker(
        jobs=InMemoryAsyncJobRepo(),
        audio_repo=audio_repo,
        stt_repo=stt_repo,
        store=store,
    )

    result = await worker.build(user_id=1, payload={"includeAudio": False})

    with zipfile.ZipFile(io.BytesIO(result.data)) as archive:
        assert not [n for n in archive.namelist() if n.endswith(".audio")]
        assert f"sources/{audio_id}/{audio_id}.srt" in archive.namelist()


async def test_export_range_filter(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    store: InMemoryStore,
) -> None:
    await _seed(audio_repo, stt_repo, store, start=BASE - timedelta(days=30))
    await _seed(audio_repo, stt_repo, store, start=BASE)
    worker = ExportWorker(
        jobs=InMemoryAsyncJobRepo(),
        audio_repo=audio_repo,
        stt_repo=stt_repo,
        store=store,
    )

    result = await worker.build(
        user_id=1, payload={"from": (BASE - timedelta(days=1)).isoformat(), "includeAudio": False}
    )

    with zipfile.ZipFile(io.BytesIO(result.data)) as archive:
        index = json.loads(archive.read("manifest.json"))
    assert index["sourceCount"] == 1


async def test_worker_marks_job_done_with_artifact(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    store: InMemoryStore,
) -> None:
    await _seed(audio_repo, stt_repo, store)
    jobs = InMemoryAsyncJobRepo()
    job = await jobs.create(user_id=1, job_type="export", payload={"includeAudio": False})
    worker = ExportWorker(jobs=jobs, audio_repo=audio_repo, stt_repo=stt_repo, store=store)

    assert await worker.drain() == 1

    done = await jobs.get(user_id=1, job_id=job.id)
    assert done is not None
    assert done.status == "done"
    assert done.progress == 100
    assert done.size_bytes and done.size_bytes > 0
    assert done.result_path is not None
    assert done.result_path in store.objects


async def test_unsupported_job_type_fails_visibly(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    store: InMemoryStore,
) -> None:
    jobs = InMemoryAsyncJobRepo()
    job = await jobs.create(user_id=1, job_type="summarize", payload={})
    worker = ExportWorker(jobs=jobs, audio_repo=audio_repo, stt_repo=stt_repo, store=store)

    await worker.drain()

    failed = await jobs.get(user_id=1, job_id=job.id)
    assert failed is not None
    assert failed.status == "failed"
    assert "summarize" in (failed.error or "")


@pytest.fixture
def export_resources(resources: object) -> object:
    resources.export_jobs = InMemoryAsyncJobRepo()  # type: ignore[attr-defined]
    return resources


@pytest.fixture
async def export_client(
    settings: object, export_resources: object
) -> AsyncClient:
    from httpx import ASGITransport

    from qarecorder.main import create_app

    app = create_app(settings, resources=export_resources)  # type: ignore[arg-type]
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


async def test_create_job_returns_pending(
    export_client: AsyncClient,
    auth_headers: dict[str, str],
) -> None:
    async with export_client as client:
        response = await client.post(
            "/v1/jobs", headers=auth_headers, json={"jobType": "export"}
        )

    assert response.status_code == 202, response.text
    body = response.json()
    assert body["jobType"] == "export"
    assert body["status"] == "pending"
    assert body["progress"] == 0
    assert body["downloadUrl"] is None


async def test_download_before_done_returns_409(
    export_client: AsyncClient,
    auth_headers: dict[str, str],
) -> None:
    async with export_client as client:
        created = await client.post(
            "/v1/jobs", headers=auth_headers, json={"jobType": "export"}
        )
        job_id = created.json()["id"]
        response = await client.get(f"/v1/jobs/{job_id}/download", headers=auth_headers)

    assert response.status_code == 409


async def test_missing_job_returns_404(
    export_client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    async with export_client as client:
        response = await client.get(
            "/v1/jobs/00000000-0000-0000-0000-000000000000", headers=auth_headers
        )

    assert response.status_code == 404


async def test_summarize_is_rejected_with_501(
    export_client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    async with export_client as client:
        response = await client.post(
            "/v1/jobs", headers=auth_headers, json={"jobType": "summarize"}
        )

    assert response.status_code == 501


async def test_jobs_endpoint_501_without_queue(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    response = await client.post("/v1/jobs", headers=auth_headers, json={"jobType": "export"})

    assert response.status_code == 501


async def test_full_export_flow_through_http(
    export_client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    store: InMemoryStore,
    export_resources: object,
) -> None:
    audio_id = await _seed(audio_repo, stt_repo, store)

    async with export_client as client:
        created = await client.post(
            "/v1/jobs", headers=auth_headers, json={"jobType": "export", "includeAudio": True}
        )
        job_id = created.json()["id"]

        # 本地演示里没有后台 loop，直接驱动一次 worker
        worker = ExportWorker(
            jobs=export_resources.export_jobs,  # type: ignore[attr-defined]
            audio_repo=audio_repo,
            stt_repo=stt_repo,
            store=store,
        )
        await worker.drain()

        status = await client.get(f"/v1/jobs/{job_id}", headers=auth_headers)
        body = status.json()
        assert body["status"] == "done"
        assert body["downloadUrl"] == f"/v1/jobs/{job_id}/download"

        download = await client.get(f"/v1/jobs/{job_id}/download", headers=auth_headers)

    assert download.status_code == 200
    assert download.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(download.content)) as archive:
        assert f"sources/{audio_id}/{audio_id}.srt" in archive.namelist()

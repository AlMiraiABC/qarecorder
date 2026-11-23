"""按范围删除：条件校验、dryRun、以及「删完三处都不留残留」。

删除是唯一不可逆的操作，所以这里既测接口行为，也测真正的清理效果：
主库、对象存储、向量索引三处都得干净。
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from httpx import AsyncClient

from qarecorder.purge import PurgeWorker
from qarecorder.repositories import (
    InMemoryAudioSourceRepo,
    InMemoryPurgeTaskRepo,
    InMemorySttTextRepo,
    drafts_to_rows,
)
from qarecorder.retrieval import InMemoryVectorIndex
from qarecorder.storage import InMemoryStore, audio_object_key
from qarecorder.transcribe import SttDraft

BASE = datetime(2026, 11, 23, 1, 0, tzinfo=UTC)


async def _seed(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    store: InMemoryStore,
    *,
    start: datetime = BASE,
    texts: tuple[str, ...] = ("预算三十万",),
) -> int:
    row = await audio_repo.create(
        user_id=1,
        absolute_start=start,
        absolute_end=start + timedelta(minutes=5),
        metadata={},
    )
    key = f"1/{row.id}/audio"
    await audio_repo.mark_ready(audio_id=row.id, path=key, size_bytes=10, sha256="0" * 64)
    store.objects[key] = b"fake-audio"
    await stt_repo.replace_for_audio(
        user_id=1,
        audio_source_id=row.id,
        rows=drafts_to_rows(
            [
                SttDraft(text=t, audio_start_ms=i * 1000, audio_end_ms=i * 1000 + 900)
                for i, t in enumerate(texts)
            ],
            audio_absolute_start=start,
        ),
    )
    return row.id


@pytest.fixture
def purge_repo() -> InMemoryPurgeTaskRepo:
    return InMemoryPurgeTaskRepo()


@pytest.fixture
def index() -> InMemoryVectorIndex:
    return InMemoryVectorIndex(model_id="test", dim=4)


async def test_empty_condition_is_rejected(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    response = await client.post("/v1/deletions", headers=auth_headers, json={})

    assert response.status_code == 400
    assert "拒绝执行" in response.json()["title"]


async def test_dry_run_reports_scope_without_deleting(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    store: InMemoryStore,
    purge_repo: InMemoryPurgeTaskRepo,
    resources: object,
) -> None:
    resources.purge_tasks = purge_repo  # type: ignore[attr-defined]
    await _seed(audio_repo, stt_repo, store, texts=("一", "二"))

    response = await client.post(
        "/v1/deletions", headers=auth_headers, json={"dryRun": True}
    )
    # 没有任何条件，dryRun 也一样要拒绝
    assert response.status_code == 400

    response = await client.post(
        "/v1/deletions",
        headers=auth_headers,
        json={"from": "2026-11-01T00:00:00Z", "dryRun": True},
    )

    assert response.status_code == 200
    body = response.json()
    assert body == {
        "affectedAudioSources": 1,
        "affectedTranscripts": 2,
        "purgeTaskCount": 0,
    }
    # dryRun 不能留下任何痕迹
    assert len(audio_repo._rows) == 1
    assert store.objects
    assert await purge_repo.list_tasks(user_id=1) == []


async def test_deletion_removes_rows_and_queues_purge(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    store: InMemoryStore,
    purge_repo: InMemoryPurgeTaskRepo,
    resources: object,
) -> None:
    resources.purge_tasks = purge_repo  # type: ignore[attr-defined]
    audio_id = await _seed(audio_repo, stt_repo, store, texts=("一", "二"))

    response = await client.post(
        "/v1/deletions",
        headers=auth_headers,
        json={"audioSourceIds": [audio_id], "dryRun": False},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["affectedAudioSources"] == 1
    assert body["affectedTranscripts"] == 2
    # 1 个音频源任务 + 2 个 stt 任务
    assert body["purgeTaskCount"] == 3

    assert await audio_repo.get(user_id=1, audio_id=audio_id) is None
    items, _ = await stt_repo.list_transcripts(user_id=1)
    assert items == []
    # 主库删完时对象还在，等 worker 清
    assert audio_object_key(1, audio_id) in store.objects


async def test_purge_worker_cleans_object_store_and_index(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    store: InMemoryStore,
    purge_repo: InMemoryPurgeTaskRepo,
    index: InMemoryVectorIndex,
) -> None:
    audio_id = await _seed(audio_repo, stt_repo, store, texts=("一", "二"))
    key = audio_object_key(1, audio_id)
    stt_ids = await stt_repo.list_ids_for_audio(user_id=1, audio_source_ids=[audio_id])
    index.upsert(user_id=1, items=[(i, [1.0, 0.0, 0.0, 0.0]) for i in stt_ids])

    await purge_repo.enqueue(
        user_id=1,
        targets=[("audio_source", audio_id)] + [("stt_text", i) for i in stt_ids],
    )
    await stt_repo.delete_for_audio(user_id=1, audio_source_ids=[audio_id])
    await audio_repo.delete_many(user_id=1, audio_ids=[audio_id])

    worker = PurgeWorker(tasks=purge_repo, store=store, index=index)
    assert await worker.drain() == 3

    # 三处都不能留残留
    assert key not in store.objects
    assert index.count(user_id=1) == 0
    assert await audio_repo.get(user_id=1, audio_id=audio_id) is None
    assert [t.status for t in await purge_repo.list_tasks(user_id=1)] == ["done"] * 3


async def test_purge_worker_cleans_waveform_cache(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    store: InMemoryStore,
    purge_repo: InMemoryPurgeTaskRepo,
) -> None:
    """波形包络是单独的对象，不删就留下一份能还原录音形状的残留。"""
    from qarecorder.storage import waveform_cache_key

    audio_id = await _seed(audio_repo, stt_repo, store)
    cache_key = waveform_cache_key(audio_id)
    store.objects[cache_key] = b'{"peaks":[],"rms":[],"durationMs":0}'

    await purge_repo.enqueue(user_id=1, targets=[("audio_source", audio_id)])
    worker = PurgeWorker(tasks=purge_repo, store=store)
    await worker.drain()

    assert cache_key not in store.objects
    assert audio_object_key(1, audio_id) not in store.objects


async def test_purge_worker_retries_then_marks_failed(
    audio_repo: InMemoryAudioSourceRepo,
    store: InMemoryStore,
    purge_repo: InMemoryPurgeTaskRepo,
) -> None:
    class BoomStore(InMemoryStore):
        async def delete_object(self, *, key: str) -> None:
            raise RuntimeError("对象存储不可用")

    await purge_repo.enqueue(user_id=1, targets=[("audio_source", 7)])
    worker = PurgeWorker(tasks=purge_repo, store=BoomStore(), max_attempts=2)

    await worker.drain()
    tasks = await purge_repo.list_tasks(user_id=1)

    # 失败必须可见：状态 failed 且留着原因，不能静默成功
    assert tasks[0].status == "failed"
    assert tasks[0].attempts == 2
    assert "对象存储不可用" in (tasks[0].last_error or "")


async def test_deletion_is_scoped_to_owner(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    store: InMemoryStore,
    purge_repo: InMemoryPurgeTaskRepo,
    resources: object,
) -> None:
    resources.purge_tasks = purge_repo  # type: ignore[attr-defined]
    audio_id = await _seed(audio_repo, stt_repo, store)

    # 别人的 id：查不到，于是什么都不删
    response = await client.post(
        "/v1/deletions", headers=auth_headers, json={"audioSourceIds": [audio_id + 100]}
    )

    assert response.status_code == 200
    assert response.json()["affectedAudioSources"] == 0
    assert len(audio_repo._rows) == 1


async def test_deletion_without_purge_queue_only_allows_dry_run(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    store: InMemoryStore,
    resources: object,
) -> None:
    audio_id = await _seed(audio_repo, stt_repo, store)
    resources.purge_tasks = None  # type: ignore[attr-defined]

    dry = await client.post(
        "/v1/deletions",
        headers=auth_headers,
        json={"audioSourceIds": [audio_id], "dryRun": True},
    )
    real = await client.post(
        "/v1/deletions",
        headers=auth_headers,
        json={"audioSourceIds": [audio_id], "dryRun": False},
    )

    assert dry.status_code == 200
    assert real.status_code == 501
    assert len(audio_repo._rows) == 1


async def test_omitting_dry_run_only_previews(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    store: InMemoryStore,
    purge_repo: InMemoryPurgeTaskRepo,
    resources: object,
) -> None:
    """漏传 dryRun 不能等于「删」。规格里先统计是必经步骤，不是可选项。"""
    resources.purge_tasks = purge_repo  # type: ignore[attr-defined]
    audio_id = await _seed(audio_repo, stt_repo, store)

    response = await client.post(
        "/v1/deletions", headers=auth_headers, json={"audioSourceIds": [audio_id]}
    )

    assert response.status_code == 200
    assert response.json()["affectedAudioSources"] == 1
    assert response.json()["purgeTaskCount"] == 0
    assert len(audio_repo._rows) == 1, "只预览，不能真删"
    assert await purge_repo.list_tasks(user_id=1) == []


async def test_enqueue_is_idempotent_for_same_target(
    purge_repo: InMemoryPurgeTaskRepo,
) -> None:
    first = await purge_repo.enqueue(user_id=1, targets=[("audio_source", 3)])
    second = await purge_repo.enqueue(user_id=1, targets=[("audio_source", 3)])

    assert first == 1
    assert second == 0
    assert len(await purge_repo.list_tasks(user_id=1)) == 1

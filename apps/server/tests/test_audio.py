"""音频源与分片上传。"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta

from httpx import AsyncClient

from qarecorder.main import Resources
from qarecorder.repositories import InMemoryAudioSourceRepo, InMemorySttTextRepo
from qarecorder.storage import InMemoryStore

PROBLEM = "application/problem+json"


def _payload(start: datetime | None = None, minutes: int = 15) -> dict[str, object]:
    start = start or datetime(2026, 11, 23, 1, 0, tzinfo=UTC)
    return {
        "absoluteStartDateTime": start.isoformat(),
        "absoluteEndDateTime": (start + timedelta(minutes=minutes)).isoformat(),
        "scenes": [{"offsetMs": 0, "durationMs": 960, "labels": ["speech"], "score": 0.9}],
    }


async def _create(
    client: AsyncClient, headers: dict[str, str], **kwargs: object
) -> dict[str, object]:
    response = await client.post("/v1/audio-sources", json=_payload(**kwargs), headers=headers)  # type: ignore[arg-type]
    assert response.status_code == 201, response.text
    return response.json()


async def test_create_returns_upload_target(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    body = await _create(client, auth_headers)

    assert body["id"] == 1
    assert body["uploadUrl"] == "/v1/audio-sources/1/parts/{n}"
    assert body["partSize"] == 4


async def test_create_requires_auth(client: AsyncClient) -> None:
    response = await client.post("/v1/audio-sources", json=_payload())
    assert response.status_code == 401


async def test_get_detail_matches_list_item(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    created = await _create(client, auth_headers)
    audio_id = created["id"]

    detail = await client.get(f"/v1/audio-sources/{audio_id}", headers=auth_headers)
    assert detail.status_code == 200, detail.text

    listed = await client.get("/v1/audio-sources", headers=auth_headers)
    item = listed.json()["items"][0]

    # 契约里详情与列表共用 AudioSource，字段必须一致
    assert detail.json() == item
    assert detail.json()["status"] == "pending"
    assert "path" not in detail.json(), "对象存储 key 是内部实现，不该出现在契约里"


async def test_get_detail_404(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    response = await client.get("/v1/audio-sources/999", headers=auth_headers)
    assert response.status_code == 404
    assert response.headers["content-type"].startswith(PROBLEM)


async def test_delete_cascades_rows_and_queues_purge(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    resources: Resources,
) -> None:
    from qarecorder.repositories import InMemoryPurgeTaskRepo, drafts_to_rows
    from qarecorder.transcribe import SttDraft

    purge_repo = InMemoryPurgeTaskRepo()
    resources.purge_tasks = purge_repo

    created = await _create(client, auth_headers)
    audio_id = int(created["id"])  # type: ignore[arg-type]
    await stt_repo.replace_for_audio(
        user_id=1,
        audio_source_id=audio_id,
        rows=drafts_to_rows(
            [SttDraft(text="一句话", audio_start_ms=0, audio_end_ms=900)],
            audio_absolute_start=datetime(2026, 11, 23, 1, 0, tzinfo=UTC),
        ),
    )

    response = await client.delete(f"/v1/audio-sources/{audio_id}", headers=auth_headers)
    assert response.status_code == 204, response.text

    assert await audio_repo.get(user_id=1, audio_id=audio_id) is None
    assert await stt_repo.get_item(user_id=1, stt_id=1) is None
    tasks = await purge_repo.list_tasks(user_id=1)
    assert {(t.target_type, t.target_id) for t in tasks} == {
        ("audio_source", audio_id),
        ("stt_text", 1),
    }


async def test_delete_requires_purge_queue(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    """没有清理队列时不能删：否则对象存储会留下无人认领的音频。"""
    created = await _create(client, auth_headers)
    audio_id = created["id"]

    response = await client.delete(f"/v1/audio-sources/{audio_id}", headers=auth_headers)
    assert response.status_code == 501


async def test_delete_missing_is_404(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    response = await client.delete("/v1/audio-sources/999", headers=auth_headers)
    assert response.status_code == 404


async def test_create_rejects_inverted_range(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    start = datetime(2026, 11, 23, 1, 0, tzinfo=UTC)
    response = await client.post(
        "/v1/audio-sources",
        json={
            "absoluteStartDateTime": start.isoformat(),
            "absoluteEndDateTime": (start - timedelta(minutes=1)).isoformat(),
        },
        headers=auth_headers,
    )
    assert response.status_code == 400
    assert response.headers["content-type"].startswith(PROBLEM)


async def test_create_is_idempotent(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    headers = {**auth_headers, "Idempotency-Key": "abc-123"}
    first = await _create(client, headers)
    second = await _create(client, headers)

    assert first["id"] == second["id"]


async def test_create_without_idempotency_key_creates_new(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    first = await _create(client, auth_headers)
    second = await _create(client, auth_headers)
    assert first["id"] != second["id"]


async def test_upload_part_and_list(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    audio = await _create(client, auth_headers)
    audio_id = audio["id"]

    for n, chunk in ((1, b"abcd"), (2, b"efgh")):
        response = await client.put(
            f"/v1/audio-sources/{audio_id}/parts/{n}", content=chunk, headers=auth_headers
        )
        assert response.status_code == 204

    listing = await client.get(f"/v1/audio-sources/{audio_id}/parts", headers=auth_headers)
    assert listing.status_code == 200
    parts = listing.json()["parts"]
    assert [p["n"] for p in parts] == [1, 2]
    assert [p["size"] for p in parts] == [4, 4]


async def test_upload_part_overwrites_same_number(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    audio = await _create(client, auth_headers)
    audio_id = audio["id"]

    await client.put(f"/v1/audio-sources/{audio_id}/parts/1", content=b"aaaa", headers=auth_headers)
    await client.put(f"/v1/audio-sources/{audio_id}/parts/1", content=b"bbbb", headers=auth_headers)

    listing = await client.get(f"/v1/audio-sources/{audio_id}/parts", headers=auth_headers)
    assert len(listing.json()["parts"]) == 1


async def test_upload_rejects_empty_part(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    audio = await _create(client, auth_headers)
    response = await client.put(
        f"/v1/audio-sources/{audio['id']}/parts/1", content=b"", headers=auth_headers
    )
    assert response.status_code == 400


async def test_upload_rejects_oversized_part(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    audio = await _create(client, auth_headers)
    response = await client.put(
        f"/v1/audio-sources/{audio['id']}/parts/1", content=b"x" * 17, headers=auth_headers
    )
    assert response.status_code == 413


async def test_upload_rejects_out_of_range_number(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    audio = await _create(client, auth_headers)
    response = await client.put(
        f"/v1/audio-sources/{audio['id']}/parts/0", content=b"abcd", headers=auth_headers
    )
    assert response.status_code == 400


async def test_upload_to_missing_audio_source(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    response = await client.put(
        "/v1/audio-sources/999/parts/1", content=b"abcd", headers=auth_headers
    )
    assert response.status_code == 404


async def test_complete_succeeds_and_marks_ready(
    client: AsyncClient, auth_headers: dict[str, str], audio_repo: InMemoryAudioSourceRepo
) -> None:
    audio = await _create(client, auth_headers)
    audio_id = int(audio["id"])  # type: ignore[arg-type]

    data = b"abcdefgh"
    for n, chunk in ((1, data[:4]), (2, data[4:])):
        await client.put(
            f"/v1/audio-sources/{audio_id}/parts/{n}", content=chunk, headers=auth_headers
        )

    response = await client.post(
        f"/v1/audio-sources/{audio_id}/complete",
        json={"totalParts": 2, "sha256": hashlib.sha256(data).hexdigest()},
        headers=auth_headers,
    )
    assert response.status_code == 202, response.text
    assert response.json()["status"] == "ready"
    assert response.json()["sizeBytes"] == 8

    row = await audio_repo.get(user_id=1, audio_id=audio_id)
    assert row is not None
    assert row.status == "ready"
    assert row.size_bytes == 8
    assert row.path == f"1/{audio_id}/audio"


async def test_complete_rejects_sha_mismatch_and_cleans_object(
    client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    store: InMemoryStore,
) -> None:
    audio = await _create(client, auth_headers)
    audio_id = int(audio["id"])  # type: ignore[arg-type]
    await client.put(f"/v1/audio-sources/{audio_id}/parts/1", content=b"abcd", headers=auth_headers)

    response = await client.post(
        f"/v1/audio-sources/{audio_id}/complete",
        json={"totalParts": 1, "sha256": "0" * 64},
        headers=auth_headers,
    )
    assert response.status_code == 409
    assert response.headers["content-type"].startswith(PROBLEM)

    # 合错了的产物必须删掉，否则会留下一个内容不受信任的对象
    assert store.objects == {}
    row = await audio_repo.get(user_id=1, audio_id=audio_id)
    assert row is not None and row.status == "pending"


async def test_complete_rejects_missing_parts(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    audio = await _create(client, auth_headers)
    audio_id = int(audio["id"])  # type: ignore[arg-type]
    await client.put(f"/v1/audio-sources/{audio_id}/parts/1", content=b"abcd", headers=auth_headers)

    response = await client.post(
        f"/v1/audio-sources/{audio_id}/complete",
        json={"totalParts": 2, "sha256": hashlib.sha256(b"abcdefgh").hexdigest()},
        headers=auth_headers,
    )
    assert response.status_code == 409


async def test_complete_twice_is_rejected(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    audio = await _create(client, auth_headers)
    audio_id = int(audio["id"])  # type: ignore[arg-type]
    data = b"abcd"
    await client.put(f"/v1/audio-sources/{audio_id}/parts/1", content=data, headers=auth_headers)
    body = {"totalParts": 1, "sha256": hashlib.sha256(data).hexdigest()}

    first = await client.post(
        f"/v1/audio-sources/{audio_id}/complete", json=body, headers=auth_headers
    )
    assert first.status_code == 202

    second = await client.post(
        f"/v1/audio-sources/{audio_id}/complete", json=body, headers=auth_headers
    )
    assert second.status_code == 409


async def test_upload_after_complete_is_rejected(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    audio = await _create(client, auth_headers)
    audio_id = int(audio["id"])  # type: ignore[arg-type]
    data = b"abcd"
    await client.put(f"/v1/audio-sources/{audio_id}/parts/1", content=data, headers=auth_headers)
    await client.post(
        f"/v1/audio-sources/{audio_id}/complete",
        json={"totalParts": 1, "sha256": hashlib.sha256(data).hexdigest()},
        headers=auth_headers,
    )

    response = await client.put(
        f"/v1/audio-sources/{audio_id}/parts/2", content=b"ijkl", headers=auth_headers
    )
    assert response.status_code == 409


async def test_complete_rejects_bad_sha_format(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    audio = await _create(client, auth_headers)
    response = await client.post(
        f"/v1/audio-sources/{audio['id']}/complete",
        json={"totalParts": 1, "sha256": "not-a-hash"},
        headers=auth_headers,
    )
    assert response.status_code == 400

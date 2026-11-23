"""S3Store 的真实集成测试。

用 moto 起一个本地 S3 服务，让 boto3 走真实 HTTP —— 覆盖分页、ETag、流式读取
这些只在内存实现里验证不到的分支。

无需 Docker：moto 是 Python 进程。
"""

from __future__ import annotations

import hashlib
import socket

import pytest
from moto.server import ThreadedMotoServer

from qarecorder.storage import S3Store

pytestmark = pytest.mark.integration

BUCKET = "audio-test"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="module")
def s3_endpoint() -> str:
    port = _free_port()
    server = ThreadedMotoServer(ip_address="127.0.0.1", port=port)
    server.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.stop()


@pytest.fixture
def store(s3_endpoint: str) -> S3Store:
    return S3Store(
        endpoint=s3_endpoint,
        access_key="test",
        secret_key="test",
        bucket=BUCKET,
        region="us-east-1",
    )


async def test_ensure_bucket_is_idempotent(store: S3Store) -> None:
    await store.ensure_bucket()
    await store.ensure_bucket()


async def test_put_and_list_parts_in_order(store: S3Store) -> None:
    await store.ensure_bucket()
    await store.put_part(audio_id=11, number=2, data=b"2222")
    await store.put_part(audio_id=11, number=1, data=b"1111")
    await store.put_part(audio_id=11, number=3, data=b"3333")

    parts = await store.list_parts(audio_id=11)

    assert [p.number for p in parts] == [1, 2, 3]
    assert [p.size for p in parts] == [4, 4, 4]
    assert all(p.etag for p in parts)


async def test_parts_are_isolated_per_audio(store: S3Store) -> None:
    await store.ensure_bucket()
    await store.put_part(audio_id=21, number=1, data=b"aaaa")
    await store.put_part(audio_id=22, number=1, data=b"bbbb")

    assert [p.size for p in await store.list_parts(audio_id=21)] == [4]
    assert [p.size for p in await store.list_parts(audio_id=22)] == [4]


async def test_put_part_overwrites(store: S3Store) -> None:
    await store.ensure_bucket()
    await store.put_part(audio_id=31, number=1, data=b"old!")
    await store.put_part(audio_id=31, number=1, data=b"new!")

    parts = await store.list_parts(audio_id=31)
    assert len(parts) == 1
    assert parts[0].size == 4


async def test_assemble_produces_correct_bytes_and_hash(store: S3Store) -> None:
    await store.ensure_bucket()
    payload = b"".join(bytes([i % 256]) * 1024 for i in range(6))  # 6 KiB
    chunks = [payload[i : i + 1024] for i in range(0, len(payload), 1024)]
    for n, chunk in enumerate(chunks, start=1):
        await store.put_part(audio_id=41, number=n, data=chunk)

    result = await store.assemble(audio_id=41, total_parts=len(chunks), key="u/41/audio")

    assert result.size == len(payload)
    assert result.sha256 == hashlib.sha256(payload).hexdigest()
    assert await store.get_object_bytes(key="u/41/audio") == payload


async def test_assemble_rejects_gap(store: S3Store) -> None:
    await store.ensure_bucket()
    await store.put_part(audio_id=51, number=1, data=b"1111")
    await store.put_part(audio_id=51, number=3, data=b"3333")

    with pytest.raises(ValueError, match="分片不连续"):
        await store.assemble(audio_id=51, total_parts=3, key="u/51/audio")


async def test_assemble_rejects_part_count_mismatch(store: S3Store) -> None:
    await store.ensure_bucket()
    await store.put_part(audio_id=61, number=1, data=b"1111")

    with pytest.raises(ValueError):
        await store.assemble(audio_id=61, total_parts=2, key="u/61/audio")


async def test_delete_parts_removes_all(store: S3Store) -> None:
    await store.ensure_bucket()
    for n in (1, 2, 3):
        await store.put_part(audio_id=71, number=n, data=b"xxxx")

    await store.delete_parts(audio_id=71)

    assert await store.list_parts(audio_id=71) == []


async def test_delete_object_removes_assembled(store: S3Store) -> None:
    await store.ensure_bucket()
    await store.put_part(audio_id=81, number=1, data=b"1111")
    await store.assemble(audio_id=81, total_parts=1, key="u/81/audio")

    await store.delete_object(key="u/81/audio")

    assert await store.get_object_bytes(key="u/81/audio") is None

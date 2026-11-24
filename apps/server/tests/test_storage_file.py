"""本地文件存储：与内存/S3 实现语义一致，但跨进程持久。

这里最要紧的两条是「重启后数据还在」和「键不能逃出根目录」。
前者决定它能否替代内存实现做开发环境，后者是唯一的安全边界。
"""

from __future__ import annotations

import hashlib

import pytest

from qarecorder.storage import FileStore


@pytest.fixture
def store(tmp_path: object) -> FileStore:
    return FileStore(tmp_path)  # type: ignore[arg-type]


async def test_put_and_list_parts_sorted(store: FileStore) -> None:
    await store.put_part(audio_id=1, number=3, data=b"ccc")
    await store.put_part(audio_id=1, number=1, data=b"a")
    await store.put_part(audio_id=1, number=2, data=b"bb")

    parts = await store.list_parts(audio_id=1)

    assert [p.number for p in parts] == [1, 2, 3]
    assert [p.size for p in parts] == [1, 2, 3]
    assert parts[0].etag == hashlib.md5(b"a").hexdigest()


async def test_put_part_overwrites_same_number(store: FileStore) -> None:
    await store.put_part(audio_id=1, number=1, data=b"old")
    info = await store.put_part(audio_id=1, number=1, data=b"newer")

    parts = await store.list_parts(audio_id=1)

    assert len(parts) == 1
    assert parts[0].size == len(b"newer")
    assert info.etag == hashlib.md5(b"newer").hexdigest()


async def test_list_parts_of_unknown_audio_is_empty(store: FileStore) -> None:
    assert await store.list_parts(audio_id=999) == []


async def test_delete_parts_removes_all(store: FileStore) -> None:
    await store.put_part(audio_id=1, number=1, data=b"x")
    await store.put_part(audio_id=2, number=1, data=b"y")

    await store.delete_parts(audio_id=1)

    assert await store.list_parts(audio_id=1) == []
    assert len(await store.list_parts(audio_id=2)) == 1, "不能误删别的音频源"


async def test_object_roundtrip(store: FileStore) -> None:
    await store.put_object(key="1/2/audio", data=b"hello")

    assert await store.get_object_bytes(key="1/2/audio") == b"hello"
    assert await store.get_object_bytes(key="1/3/audio") is None


async def test_object_put_overwrites(store: FileStore) -> None:
    await store.put_object(key="k", data=b"v1")
    await store.put_object(key="k", data=b"v2")

    assert await store.get_object_bytes(key="k") == b"v2"


async def test_object_range_is_inclusive(store: FileStore) -> None:
    await store.put_object(key="k", data=bytes(range(64)))

    assert await store.get_object_range(key="k", start=10, end=19) == bytes(range(10, 20))
    assert await store.get_object_range(key="k", start=60, end=63) == bytes(range(60, 64))


async def test_object_range_beyond_end_is_clipped(store: FileStore) -> None:
    """HTTP Range 的末尾常被客户端写大，按可读部分返回而不是报错。"""
    await store.put_object(key="k", data=bytes(range(64)))

    assert await store.get_object_range(key="k", start=60, end=999) == bytes(range(60, 64))


async def test_object_range_inverted_is_none(store: FileStore) -> None:
    await store.put_object(key="k", data=b"abc")

    assert await store.get_object_range(key="k", start=2, end=1) is None


async def test_object_range_missing_object_is_none(store: FileStore) -> None:
    assert await store.get_object_range(key="nope", start=0, end=1) is None


async def test_delete_object_is_idempotent(store: FileStore) -> None:
    await store.put_object(key="k", data=b"v")

    await store.delete_object(key="k")
    await store.delete_object(key="k")  # 再删一次不该抛

    assert await store.get_object_bytes(key="k") is None


async def test_assemble_concatenates_and_hashes(store: FileStore) -> None:
    chunks = [b"abc", b"de", b"fghi"]
    for n, chunk in enumerate(chunks, start=1):
        await store.put_part(audio_id=7, number=n, data=chunk)

    result = await store.assemble(audio_id=7, total_parts=3, key="1/7/audio")

    expected = b"".join(chunks)
    assert result.size == len(expected)
    assert result.sha256 == hashlib.sha256(expected).hexdigest()
    assert await store.get_object_bytes(key="1/7/audio") == expected


async def test_assemble_rejects_missing_part(store: FileStore) -> None:
    await store.put_part(audio_id=1, number=1, data=b"a")
    await store.put_part(audio_id=1, number=3, data=b"c")

    with pytest.raises(ValueError, match="分片不连续"):
        await store.assemble(audio_id=1, total_parts=3, key="1/1/audio")


async def test_assemble_rejects_extra_parts(store: FileStore) -> None:
    for n in (1, 2, 3):
        await store.put_part(audio_id=1, number=n, data=b"x")

    with pytest.raises(ValueError, match="分片不连续"):
        await store.assemble(audio_id=1, total_parts=2, key="1/1/audio")


async def test_assemble_with_empty_part_keeps_shape(store: FileStore) -> None:
    """空分片也算「存在」——总长度由上传端决定，存储层不该替它判错。"""
    await store.put_part(audio_id=1, number=1, data=b"")
    await store.put_part(audio_id=1, number=2, data=b"abc")

    result = await store.assemble(audio_id=1, total_parts=2, key="1/1/audio")

    assert result.size == 3


async def test_data_survives_new_instance(tmp_path: object) -> None:
    """跨进程持久是它存在的理由：新实例指向同一目录必须能读到。"""
    first = FileStore(tmp_path)  # type: ignore[arg-type]
    await first.put_object(key="1/2/audio", data=b"persisted")
    await first.put_part(audio_id=2, number=1, data=b"part")

    second = FileStore(tmp_path)  # type: ignore[arg-type]

    assert await second.get_object_bytes(key="1/2/audio") == b"persisted"
    assert len(await second.list_parts(audio_id=2)) == 1


async def test_nested_keys_create_directories(store: FileStore) -> None:
    await store.put_object(key="1/exports/abc.zip", data=b"zip")

    assert await store.get_object_bytes(key="1/exports/abc.zip") == b"zip"


@pytest.mark.parametrize(
    "bad_key",
    ["", "../escape", "1/../../escape", "/absolute/path"],
)
async def test_rejects_escaping_keys(store: FileStore, bad_key: str) -> None:
    """键由服务端生成，但写错的键不该能把文件写到根目录之外。"""
    with pytest.raises(ValueError):
        await store.put_object(key=bad_key, data=b"x")


async def test_rejects_escaping_key_on_read(store: FileStore) -> None:
    with pytest.raises(ValueError):
        await store.get_object_bytes(key="../etc/passwd")


async def test_no_temp_files_left_behind(store: FileStore) -> None:
    """原子写用的临时文件必须清理，否则删掉的对象在磁盘上还有残影。"""
    await store.put_object(key="a/b/c", data=b"x")
    await store.put_part(audio_id=1, number=1, data=b"y")
    await store.assemble(audio_id=1, total_parts=1, key="1/1/audio")

    leftovers = [
        p
        for p in store.root.rglob("*")
        if p.is_file() and (p.name.startswith(".tmp-") or p.name.startswith(".assemble-"))
    ]

    assert leftovers == []

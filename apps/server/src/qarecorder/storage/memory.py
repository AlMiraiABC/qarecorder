"""内存实现，供单元测试使用。"""

from __future__ import annotations

import hashlib

from .base import AssembleResult, PartInfo


class InMemoryStore:
    def __init__(self) -> None:
        self._parts: dict[int, dict[int, bytes]] = {}
        self.objects: dict[str, bytes] = {}

    async def put_part(self, *, audio_id: int, number: int, data: bytes) -> PartInfo:
        bucket = self._parts.setdefault(audio_id, {})
        bucket[number] = data
        return PartInfo(number=number, size=len(data), etag=hashlib.md5(data).hexdigest())

    async def list_parts(self, *, audio_id: int) -> list[PartInfo]:
        bucket = self._parts.get(audio_id, {})
        return [
            PartInfo(number=n, size=len(data), etag=hashlib.md5(data).hexdigest())
            for n, data in sorted(bucket.items())
        ]

    async def delete_parts(self, *, audio_id: int) -> None:
        self._parts.pop(audio_id, None)

    async def delete_object(self, *, key: str) -> None:
        self.objects.pop(key, None)

    async def put_object(self, *, key: str, data: bytes) -> None:
        self.objects[key] = data

    async def get_object_bytes(self, *, key: str) -> bytes | None:
        return self.objects.get(key)

    async def get_object_range(self, *, key: str, start: int, end: int) -> bytes | None:
        blob = self.objects.get(key)
        if blob is None or start > end:
            return None
        return blob[start : end + 1]

    async def assemble(self, *, audio_id: int, total_parts: int, key: str) -> AssembleResult:
        bucket = self._parts.get(audio_id, {})
        numbers = sorted(bucket)
        if numbers != list(range(1, total_parts + 1)):
            raise ValueError(f"分片不连续：已有 {numbers}，期望 1..{total_parts}")

        digest = hashlib.sha256()
        chunks: list[bytes] = []
        for n in numbers:
            data = bucket[n]
            digest.update(data)
            chunks.append(data)

        blob = b"".join(chunks)
        self.objects[key] = blob
        return AssembleResult(size=len(blob), sha256=digest.hexdigest())

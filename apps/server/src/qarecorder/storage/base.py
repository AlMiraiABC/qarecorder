"""对象存储抽象。

上传分两态：
- 分片态：每个分片是独立对象，key 带 part 前缀
- 合并态：按序读分片、边读边算 sha256、写最终对象、删分片

抽象成 Protocol 是为了让路由层可测：测试用内存实现，生产用 S3。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


def audio_object_key(user_id: int, audio_id: int) -> str:
    """合并态对象的键。

    确定性拼出来而不是存库：清理任务要重建这个 key 去删对象，而那时音频源记录
    已经从主库消失了，靠「存一份副本」迟早会过期。
    """
    return f"{user_id}/{audio_id}/audio"


def waveform_cache_key(audio_id: int) -> str:
    """波形包络缓存。同样需要确定性重建：删除音频源时要能删掉它。"""
    return f"waveforms/{audio_id}.json"


@dataclass(frozen=True)
class PartInfo:
    number: int
    size: int
    etag: str


@dataclass(frozen=True)
class AssembleResult:
    size: int
    sha256: str


class AudioStore(Protocol):
    async def put_part(self, *, audio_id: int, number: int, data: bytes) -> PartInfo: ...

    async def list_parts(self, *, audio_id: int) -> list[PartInfo]: ...

    async def delete_parts(self, *, audio_id: int) -> None: ...

    async def delete_object(self, *, key: str) -> None: ...

    async def put_object(self, *, key: str, data: bytes) -> None: ...

    async def get_object_bytes(self, *, key: str) -> bytes | None: ...

    async def get_object_range(self, *, key: str, start: int, end: int) -> bytes | None:
        """闭区间 [start, end]，用于 HTTP Range 回放。"""
        ...

    async def assemble(self, *, audio_id: int, total_parts: int, key: str) -> AssembleResult:
        """按序合并分片。分片不连续或数量不符时抛 ValueError。"""
        ...

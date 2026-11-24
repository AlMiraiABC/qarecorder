"""对象存储。"""

from .base import AssembleResult, AudioStore, PartInfo, audio_object_key, waveform_cache_key
from .file import FileStore
from .memory import InMemoryStore
from .s3 import S3Store

__all__ = [
    "AssembleResult",
    "AudioStore",
    "FileStore",
    "InMemoryStore",
    "PartInfo",
    "S3Store",
    "audio_object_key",
    "waveform_cache_key",
]

"""音频解码、人声检测与分段。"""

from .decode import (
    TARGET_RATE as SAMPLE_RATE,
)
from .decode import (
    DecodeError,
    audio_duration_ms,
    decode_to_pcm,
    duration_ms,
    iter_pcm_windows,
)
from .segment import Segment, SpeechSpan, VadParams, normalize_spans
from .vad import EnergyVad, SileroVad, Vad
from .waveform import CACHE_BUCKETS, compute_envelope, resample

__all__ = [
    "CACHE_BUCKETS",
    "SAMPLE_RATE",
    "DecodeError",
    "EnergyVad",
    "Segment",
    "SileroVad",
    "SpeechSpan",
    "Vad",
    "VadParams",
    "audio_duration_ms",
    "compute_envelope",
    "decode_to_pcm",
    "duration_ms",
    "iter_pcm_windows",
    "normalize_spans",
    "resample",
]

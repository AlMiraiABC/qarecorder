"""解码归一：任意容器 → 16kHz / 单声道 / float32。"""

from __future__ import annotations

import io
import math
import wave

import numpy as np
import pytest

from qarecorder.audio import (
    DecodeError,
    audio_duration_ms,
    decode_to_pcm,
    duration_ms,
    iter_pcm_windows,
)


def make_wav(
    *, sample_rate: int = 16_000, channels: int = 1, seconds: float = 1.0, freq: float = 440.0
) -> io.BytesIO:
    samples = int(sample_rate * seconds)
    t = np.arange(samples) / sample_rate
    signal = 0.5 * np.sin(2 * math.pi * freq * t)
    pcm16 = (signal * 32767).astype(np.int16)
    if channels == 2:
        pcm16 = np.repeat(pcm16[:, None], 2, axis=1).reshape(-1)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm16.tobytes())
    buf.seek(0)
    return buf


def test_decodes_16k_mono() -> None:
    pcm = decode_to_pcm(make_wav(seconds=1.0))

    assert pcm.dtype == np.float32
    assert pcm.ndim == 1
    assert abs(len(pcm) - 16_000) <= 16
    assert duration_ms(pcm) == pytest.approx(1000, abs=2)


def test_resamples_44k_to_16k() -> None:
    pcm = decode_to_pcm(make_wav(sample_rate=44_100, seconds=1.0))

    assert abs(len(pcm) - 16_000) <= 64
    assert duration_ms(pcm) == pytest.approx(1000, abs=5)


def test_downmixes_stereo_to_mono() -> None:
    pcm = decode_to_pcm(make_wav(channels=2, seconds=0.5))

    assert pcm.ndim == 1
    assert abs(len(pcm) - 8_000) <= 32


def test_values_within_unit_range() -> None:
    pcm = decode_to_pcm(make_wav(seconds=0.2))

    assert float(pcm.min()) >= -1.0
    assert float(pcm.max()) <= 1.0
    assert float(np.abs(pcm).max()) > 0.3  # 幅值 0.5 的正弦，不该被压平


def test_rejects_garbage_input() -> None:
    with pytest.raises(DecodeError):
        decode_to_pcm(io.BytesIO(b"this is definitely not audio"))


def test_rejects_empty_stream() -> None:
    with pytest.raises(DecodeError):
        decode_to_pcm(io.BytesIO(b""))


# ------------------------------------------------------------------ 流式解码


def test_windows_never_exceed_window_size() -> None:
    """单次持有的 PCM 不超过一个窗口——这是长录音不 OOM 的前提。"""
    stream = make_wav(seconds=12.0)
    win_ms = 2_000
    expected = int(16_000 * win_ms / 1000)

    sizes = [chunk.size for _, chunk in iter_pcm_windows(stream, window_ms=win_ms)]

    assert sizes, "应当至少产出一个窗口"
    assert max(sizes) <= expected


def test_windows_cover_all_samples_without_overlap() -> None:
    stream = make_wav(seconds=5.5)
    full = decode_to_pcm(make_wav(seconds=5.5))

    chunks = [chunk for _, chunk in iter_pcm_windows(stream, window_ms=2_000)]

    assert sum(c.size for c in chunks) == full.size
    assert abs(sum(c.size for c in chunks) / 16_000 - 5.5) < 0.1


def test_overlapping_windows_repeat_the_overlap() -> None:
    stream = make_wav(seconds=6.0)
    win_ms, step_ms = 4_000, 2_000

    windows = [
        (start, chunk.size)
        for start, chunk in iter_pcm_windows(stream, window_ms=win_ms, step_ms=step_ms)
    ]

    assert [start for start, _ in windows] == [0, 2_000, 4_000]
    assert windows[0][1] == int(16_000 * 4.0)


def test_audio_duration_reads_header_without_decoding() -> None:
    assert audio_duration_ms(make_wav(seconds=3.0)) == pytest.approx(3_000, abs=50)


def test_audio_duration_returns_none_for_garbage() -> None:
    assert audio_duration_ms(io.BytesIO(b"not audio at all")) is None

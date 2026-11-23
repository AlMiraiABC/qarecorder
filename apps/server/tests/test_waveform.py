"""波形降采样。纯计算，不依赖外部服务。"""

from __future__ import annotations

import math

import numpy as np

from qarecorder.audio import compute_envelope, resample


def _tone(seconds: float, amp: float = 0.5, sr: int = 16_000) -> np.ndarray:
    t = np.arange(int(sr * seconds)) / sr
    return (amp * np.sin(2 * math.pi * 440 * t)).astype(np.float32)


def test_empty_pcm_returns_empty() -> None:
    assert compute_envelope(np.array([], dtype=np.float32), 100) == ([], [])


def test_bucket_count_matches_request() -> None:
    peaks, rms = compute_envelope(_tone(1.0), 50)

    assert len(peaks) == 50
    assert len(rms) == 50


def test_bucket_count_capped_by_sample_count() -> None:
    pcm = np.ones(10, dtype=np.float32)
    peaks, _ = compute_envelope(pcm, 100)

    assert len(peaks) == 10


def test_values_normalized_to_unit_range() -> None:
    pcm = np.concatenate([_tone(0.5, amp=0.1), _tone(0.5, amp=0.9)])

    peaks, rms = compute_envelope(pcm, 20)

    assert max(peaks) == 1.0
    assert max(rms) == 1.0
    assert all(0.0 <= p <= 1.0 for p in peaks)
    assert all(0.0 <= r <= 1.0 for r in rms)


def test_silence_stays_flat() -> None:
    peaks, rms = compute_envelope(np.zeros(16_000, dtype=np.float32), 16)

    assert peaks == [0.0] * 16
    assert rms == [0.0] * 16


def test_loud_region_produces_higher_peak() -> None:
    pcm = np.concatenate(
        [np.zeros(8000, dtype=np.float32), _tone(0.5, amp=0.8), np.zeros(8000, dtype=np.float32)]
    )

    peaks, _ = compute_envelope(pcm, 10)

    assert peaks[0] == 0.0
    assert peaks[5] > 0.5


def test_resample_target_matches() -> None:
    values = [i / 100 for i in range(200)]

    out = resample(values, 40)

    assert len(out) == 40


def test_resample_upward_returns_original() -> None:
    values = [0.1, 0.2, 0.3]

    assert resample(values, 10) == values


def test_resample_preserves_peaks() -> None:
    values = [0.0] * 50 + [1.0] + [0.0] * 49

    out = resample(values, 10)

    assert max(out) == 1.0


def test_resample_empty() -> None:
    assert resample([], 10) == []
    assert resample([0.5], 0) == []

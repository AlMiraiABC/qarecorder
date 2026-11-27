"""人声检测。用合成信号验证边界，不依赖真实录音。"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qarecorder.audio import EnergyVad, SpeechSpan, normalize_spans

SR = 16_000


def _tone(seconds: float, freq: float = 440.0, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    return (amp * np.sin(2 * math.pi * freq * t)).astype(np.float32)


def _silence(seconds: float) -> np.ndarray:
    return np.zeros(int(SR * seconds), dtype=np.float32)


def test_energy_vad_finds_speech_between_silence() -> None:
    pcm = np.concatenate([_silence(1.0), _tone(1.0), _silence(1.0)])

    spans = EnergyVad().detect(pcm, SR)

    assert len(spans) == 1
    assert spans[0].start_ms == pytest.approx(1000, abs=60)
    assert spans[0].end_ms == pytest.approx(2000, abs=60)


def test_energy_vad_returns_empty_for_pure_silence() -> None:
    assert EnergyVad().detect(_silence(2.0), SR) == []


def test_energy_vad_returns_empty_for_empty_input() -> None:
    assert EnergyVad().detect(np.array([], dtype=np.float32), SR) == []


def test_energy_vad_detects_two_separated_bursts() -> None:
    pcm = np.concatenate([_tone(0.5), _silence(1.0), _tone(0.5)])

    spans = EnergyVad().detect(pcm, SR)

    assert len(spans) == 2
    assert spans[0].end_ms < spans[1].start_ms


def test_normalize_after_energy_vad_produces_usable_segments() -> None:
    """两段之间 1 秒静音 > 300ms，规范化后仍是两段，且各自带上 padding。"""
    pcm = np.concatenate([_tone(0.5), _silence(1.0), _tone(0.5)])
    total_ms = int(len(pcm) / SR * 1000)

    spans = EnergyVad().detect(pcm, SR)
    segments = normalize_spans(spans, total_ms=total_ms)

    assert len(segments) == 2
    assert segments[0].start_ms == 0
    assert segments[0].end_ms > 500
    assert segments[1].end_ms == total_ms


def test_silero_requires_16k() -> None:
    from qarecorder.audio import SileroVad

    with pytest.raises(ValueError, match="16kHz"):
        SileroVad().detect(_tone(0.5), 8_000)


def test_silero_runs_on_16k_input() -> None:
    """纯音不一定被判为语音，这里只验证调用链通、返回结构正确。"""

    from qarecorder.audio import SileroVad

    spans = SileroVad().detect(_tone(1.0), SR)

    assert isinstance(spans, list)
    assert all(isinstance(s, SpeechSpan) and s.end_ms >= s.start_ms for s in spans)


def test_silero_empty_input_does_not_load_model() -> None:
    from qarecorder.audio import SileroVad

    vad = SileroVad()
    assert vad.detect(np.array([], dtype=np.float32), SR) == []
    assert vad._model is None


def test_silero_preserves_options_offsets_and_reuses_model(monkeypatch) -> None:
    from unittest.mock import Mock

    import silero_vad

    from qarecorder.audio import SileroVad

    model = object()
    load = Mock(return_value=model)
    detect = Mock(return_value=[{"start": 1600, "end": 9600}])
    monkeypatch.setattr(silero_vad, "load_silero_vad", load)
    monkeypatch.setattr(silero_vad, "get_speech_timestamps", detect)
    vad = SileroVad(threshold=0.7, min_silence_ms=300)
    pcm = _tone(1.0).astype(np.float64)

    for _ in range(2):
        assert vad.detect(pcm, SR) == [SpeechSpan(100, 600)]

    load.assert_called_once_with(onnx=True)
    assert detect.call_count == 2
    args, kwargs = detect.call_args
    np.testing.assert_array_equal(args[0], pcm.astype(np.float32))
    assert args[1] is model
    assert kwargs == {
        "sampling_rate": SR,
        "threshold": 0.7,
        "min_speech_duration_ms": 0,
        "min_silence_duration_ms": 300,
        "speech_pad_ms": 0,
        "return_seconds": False,
    }


def test_mask_to_spans_covers_open_tail() -> None:
    from qarecorder.audio.vad import _mask_to_spans

    spans = _mask_to_spans(np.array([False, True, True]), frame_ms=30)

    assert spans == [SpeechSpan(30, 90)]

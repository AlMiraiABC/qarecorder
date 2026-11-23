"""转写管线：偏移换算与切片。用假 VAD / 假 ASR，不加载模型。"""

from __future__ import annotations

import numpy as np
import pytest

from qarecorder.audio import EnergyVad, SpeechSpan, VadParams
from qarecorder.transcribe import FakeAsr, Utterance, slice_pcm, transcribe_pcm

SR = 16_000


def _pcm(seconds: float, *, value: float = 0.1) -> np.ndarray:
    return np.full(int(SR * seconds), value, dtype=np.float32)


class StubVad:
    def __init__(self, spans: list[SpeechSpan]) -> None:
        self._spans = spans

    def detect(self, pcm: np.ndarray, sample_rate: int) -> list[SpeechSpan]:
        return list(self._spans)


def test_slice_pcm_converts_ms_to_samples() -> None:
    pcm = np.arange(SR, dtype=np.float32)  # 1 秒

    chunk = slice_pcm(pcm, start_ms=100, end_ms=200, sample_rate=SR)

    assert len(chunk) == 1600
    assert chunk[0] == 1600


def test_slice_pcm_clamps_to_bounds() -> None:
    pcm = _pcm(1.0)

    chunk = slice_pcm(pcm, start_ms=900, end_ms=5000, sample_rate=SR)

    assert len(chunk) == 1600  # 只到音频末尾


def test_empty_pcm_returns_no_drafts() -> None:
    drafts = transcribe_pcm(
        np.array([], dtype=np.float32), SR, vad=StubVad([]), asr=FakeAsr()
    )
    assert drafts == []


def test_offsets_are_accumulated_per_segment() -> None:
    """第二段的偏移必须加上第一段的起点，否则会全部挤到开头。"""
    params = VadParams(pad_ms=0, min_silence_ms=500)
    pcm = _pcm(4.0)
    vad = StubVad([SpeechSpan(0, 1000), SpeechSpan(2000, 3000)])
    asr = FakeAsr(
        [
            [Utterance(start_ms=100, end_ms=500, text="第一段")],
            [Utterance(start_ms=200, end_ms=600, text="第二段")],
        ]
    )

    drafts = transcribe_pcm(pcm, SR, vad=vad, asr=asr, params=params)

    assert [(d.text, d.audio_start_ms, d.audio_end_ms) for d in drafts] == [
        ("第一段", 100, 500),
        ("第二段", 2200, 2600),
    ]


def test_asr_receives_each_segment_slice() -> None:
    params = VadParams(pad_ms=0, min_silence_ms=500)
    pcm = _pcm(3.0)
    vad = StubVad([SpeechSpan(0, 1000), SpeechSpan(2000, 3000)])
    asr = FakeAsr()

    transcribe_pcm(pcm, SR, vad=vad, asr=asr, params=params)

    # 每段 1 秒 = 16000 样本
    assert asr.calls == [16_000, 16_000]


def test_padding_expands_the_slice() -> None:
    params = VadParams(pad_ms=200, min_silence_ms=500)
    pcm = _pcm(3.0)
    vad = StubVad([SpeechSpan(1000, 1500)])
    asr = FakeAsr()

    drafts = transcribe_pcm(pcm, SR, vad=vad, asr=asr, params=params)

    # 800..1700 = 900ms
    assert asr.calls == [int(900 * SR / 1000)]
    assert drafts[0].audio_start_ms >= 800
    assert drafts[0].audio_end_ms <= 1700


def test_utterance_clamped_to_segment_end() -> None:
    params = VadParams(pad_ms=0, min_silence_ms=500)
    pcm = _pcm(3.0)
    vad = StubVad([SpeechSpan(0, 1000)])
    # ASR 报的结束时间超出片段长度
    asr = FakeAsr([[Utterance(start_ms=0, end_ms=5000, text="越界")]])

    drafts = transcribe_pcm(pcm, SR, vad=vad, asr=asr, params=params)

    assert drafts[0].audio_end_ms == 1000


def test_short_spans_are_dropped_before_asr() -> None:
    pcm = _pcm(3.0)
    vad = StubVad([SpeechSpan(1000, 1100)])  # 100ms < 250ms
    asr = FakeAsr()

    drafts = transcribe_pcm(pcm, SR, vad=vad, asr=asr)

    assert drafts == []
    assert asr.calls == []


def test_end_to_end_with_energy_vad_and_fake_asr() -> None:
    import math

    silence = np.zeros(int(SR * 1.0), dtype=np.float32)
    t = np.arange(int(SR * 1.0)) / SR
    tone = (0.5 * np.sin(2 * math.pi * 440 * t)).astype(np.float32)
    pcm = np.concatenate([silence, tone, silence])

    drafts = transcribe_pcm(pcm, SR, vad=EnergyVad(), asr=FakeAsr())

    assert len(drafts) == 1
    # 能量 VAD 按 30ms 帧判定，起点可能落在 990ms，再减 200ms padding
    assert 700 <= drafts[0].audio_start_ms <= 1100
    assert drafts[0].audio_end_ms > drafts[0].audio_start_ms


@pytest.mark.parametrize("sample_rate", [16_000])
def test_draft_ordering_follows_segments(sample_rate: int) -> None:
    params = VadParams(pad_ms=0, min_silence_ms=500)
    pcm = _pcm(6.0)
    vad = StubVad([SpeechSpan(0, 500), SpeechSpan(2000, 2500), SpeechSpan(4000, 4500)])
    asr = FakeAsr()

    drafts = transcribe_pcm(pcm, sample_rate, vad=vad, asr=asr, params=params)

    starts = [d.audio_start_ms for d in drafts]
    assert starts == sorted(starts)


def test_faster_whisper_rejects_non_16k() -> None:
    pytest.importorskip("faster_whisper")
    from qarecorder.transcribe import FasterWhisperAsr

    with pytest.raises(ValueError, match="16kHz"):
        FasterWhisperAsr().transcribe(_pcm(0.5), 8_000)


# ---------------------------------------------------------------- 流式转写


def _wav(pcm: np.ndarray, *, rate: int = SR) -> bytes:
    import io
    import wave

    pcm16 = (np.clip(pcm, -1.0, 1.0) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _speech_and_silence(seconds: float = 6.0) -> np.ndarray:
    """每 3 秒放 1 秒音，其余静音。

    必须让静音占多数：EnergyVad 用「中位数 + 6dB」做门限，
    50/50 的构型会把门限抬到音调之上，于是一段都检不出来。
    """
    pcm = np.zeros(int(SR * seconds), dtype=np.float32)
    for start in range(1, int(seconds), 3):
        lo = int(SR * start)
        hi = min(len(pcm), lo + SR)
        t = np.arange(hi - lo) / SR
        pcm[lo:hi] = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    return pcm


def test_stream_matches_full_decode_within_tolerance() -> None:
    """流式与整段转写的分段边界可能差几十毫秒，但句数与位置必须对得上。

    差异来源是逐窗口 VAD：EnergyVad 的阈值按窗口中位数统计，
    帧栅格也随窗口起点移动。所以这里断言「近似一致」而不是「逐字节相同」。
    """
    from qarecorder.transcribe import transcribe_stream

    data = _wav(_speech_and_silence())
    params = VadParams(pad_ms=0, min_silence_ms=300, max_segment_ms=1_000)
    vad, asr = EnergyVad(), FakeAsr()

    full = transcribe_pcm(_speech_and_silence(), SR, vad=vad, asr=asr, params=params)
    streamed = transcribe_stream(
        __import__("io").BytesIO(data), vad=vad, asr=asr, params=params, window_ms=2_500
    )

    assert len(streamed) == len(full), "句数必须一致，漏句就是缺陷"
    for got, want in zip(streamed, full, strict=True):
        assert abs(got.audio_start_ms - want.audio_start_ms) <= 60, "起点只允许帧级误差"


def test_short_audio_uses_inline_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """短录音必须走整段解码：流式的毫秒级差异会动到已有的评测基线。"""
    import io

    from qarecorder.transcribe import transcribe_audio

    calls: list[str] = []
    real = __import__("qarecorder.transcribe.pipeline", fromlist=["x"])

    original_pcm = real.transcribe_pcm

    def spy_pcm(*args: object, **kwargs: object) -> list[object]:
        calls.append("inline")
        return original_pcm(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(real, "transcribe_pcm", spy_pcm)

    transcribe_audio(
        io.BytesIO(_wav(_speech_and_silence(4.0))),
        vad=EnergyVad(),
        asr=FakeAsr(),
        params=VadParams(pad_ms=0),
    )

    assert calls == ["inline"]


def test_long_audio_switches_to_streaming(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """超过阈值必须切流式，否则 8 小时录音会 OOM。"""
    import io

    from qarecorder.transcribe import transcribe_audio

    calls: list[str] = []
    real = __import__("qarecorder.transcribe.pipeline", fromlist=["x"])
    original_stream = real.transcribe_stream

    def spy_stream(*args: object, **kwargs: object) -> list[object]:
        calls.append("stream")
        return original_stream(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(real, "transcribe_stream", spy_stream)

    transcribe_audio(
        io.BytesIO(_wav(_speech_and_silence(4.0))),
        vad=EnergyVad(),
        asr=FakeAsr(),
        params=VadParams(pad_ms=0, max_segment_ms=500),
        inline_limit_ms=1_000,  # 4 秒音频，1 秒阈值 → 走流式
    )

    assert calls == ["stream"]


def test_overlapping_windows_fully_cover_boundary_span() -> None:
    """跨窗口接缝的段必须能在某个窗口里完整出现——这是流式不失句的前提。"""
    import io

    from qarecorder.audio import iter_pcm_windows

    data = _wav(_speech_and_silence(6.0))
    win_ms, step_ms = 4_000, 1_000
    # 横跨 4 秒接缝（也是第一个窗口的右边界）
    seg_start, seg_end = 3_900, 4_500

    covered = False
    for start_ms, pcm in iter_pcm_windows(
        io.BytesIO(data), window_ms=win_ms, step_ms=step_ms
    ):
        end_ms = start_ms + round(pcm.size / SR * 1000)
        if start_ms <= seg_start and end_ms >= seg_end:
            covered = True
            break

    assert covered, "重叠窗口不足，接缝上的段会被截断"


def test_stream_emits_nothing_when_vad_finds_no_speech() -> None:
    import io

    from qarecorder.transcribe import transcribe_stream

    class SilentVad:
        def detect(self, pcm: np.ndarray, sample_rate: int) -> list[SpeechSpan]:
            return []

    drafts = transcribe_stream(
        io.BytesIO(_wav(_speech_and_silence(4.0))),
        vad=SilentVad(),
        asr=FakeAsr(),
        params=VadParams(pad_ms=0, max_segment_ms=500),
        window_ms=2_000,
    )

    assert drafts == []


def test_stream_rejects_window_too_small() -> None:
    import io

    from qarecorder.transcribe import transcribe_stream

    with pytest.raises(ValueError, match="window_ms"):
        transcribe_stream(
            io.BytesIO(_wav(_speech_and_silence(2.0))),
            vad=StubVad([]),
            asr=FakeAsr(),
            params=VadParams(max_segment_ms=30_000),
            window_ms=10_000,
        )


def test_stream_reuses_same_stream_object() -> None:
    """两遍解码复用同一个 BytesIO：不回到开头就会读到空数据。"""
    import io

    from qarecorder.transcribe import transcribe_stream

    buf = io.BytesIO(_wav(_speech_and_silence(4.0)))
    drafts = transcribe_stream(
        buf,
        vad=EnergyVad(),
        asr=FakeAsr(),
        params=VadParams(pad_ms=0, max_segment_ms=500),
        window_ms=2_000,
    )

    assert drafts, "复用同一流对象时第二遍也必须能读到音频"

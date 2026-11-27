"""人声检测。

两种实现：
- SileroVad：生产用，使用 silero-vad 包自带的 ONNX 模型
- EnergyVad：基于帧能量的降级实现，也给测试用

两者都只输出「像人声」的区间，碎片整理交给 segment.normalize_spans。
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .segment import SpeechSpan


class Vad(Protocol):
    def detect(self, pcm: np.ndarray, sample_rate: int) -> list[SpeechSpan]: ...


class EnergyVad:
    """按帧 RMS 判断是否有人声。

    阈值为相对值：以一整段音频的 dBFS 中位数 + 偏移作为门限，
    这样不依赖绝对录音电平。
    """

    def __init__(self, *, frame_ms: int = 30, margin_db: float = 6.0) -> None:
        self.frame_ms = frame_ms
        self.margin_db = margin_db

    def detect(self, pcm: np.ndarray, sample_rate: int) -> list[SpeechSpan]:
        if pcm.size == 0:
            return []

        frame_len = max(1, int(sample_rate * self.frame_ms / 1000))
        usable = len(pcm) // frame_len * frame_len
        if usable == 0:
            return []
        frames = pcm[:usable].reshape(-1, frame_len)

        rms = np.sqrt(np.mean(np.square(frames), axis=1) + 1e-12)
        dbfs = 20.0 * np.log10(rms + 1e-12)
        threshold = float(np.median(dbfs) + self.margin_db)

        mask = dbfs > threshold
        return _mask_to_spans(mask, frame_ms=self.frame_ms)


class SileroVad:
    """使用独立 Silero ONNX 模型，首次检测时加载并复用。"""

    def __init__(self, *, threshold: float = 0.5, min_silence_ms: int = 500) -> None:
        self.threshold = threshold
        self.min_silence_ms = min_silence_ms
        self._model: object | None = None

    def detect(self, pcm: np.ndarray, sample_rate: int) -> list[SpeechSpan]:
        if sample_rate != 16_000:
            raise ValueError("Silero VAD 只接受 16kHz 输入，请先经 decode_to_pcm")

        if pcm.size == 0:
            return []

        from silero_vad import get_speech_timestamps, load_silero_vad

        if self._model is None:
            self._model = load_silero_vad(onnx=True)
        stamps = get_speech_timestamps(
            np.asarray(pcm, dtype=np.float32),
            self._model,
            sampling_rate=sample_rate,
            threshold=self.threshold,
            min_speech_duration_ms=0,
            min_silence_duration_ms=self.min_silence_ms,
            speech_pad_ms=0,  # padding 统一在 normalize_spans 里加
            return_seconds=False,
        )
        return [
            SpeechSpan(
                start_ms=round(s["start"] / sample_rate * 1000),
                end_ms=round(s["end"] / sample_rate * 1000),
            )
            for s in stamps
        ]


def _mask_to_spans(mask: np.ndarray, *, frame_ms: int) -> list[SpeechSpan]:
    spans: list[SpeechSpan] = []
    start: int | None = None
    for idx, hit in enumerate(mask):
        if hit and start is None:
            start = idx
        elif not hit and start is not None:
            spans.append(SpeechSpan(start * frame_ms, idx * frame_ms))
            start = None
    if start is not None:
        spans.append(SpeechSpan(start * frame_ms, len(mask) * frame_ms))
    return spans

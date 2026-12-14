"""人声检测。

两种实现：
- SileroVad：生产用，使用 silero-vad-lite 包自带的 ONNX 模型
- EnergyVad：基于帧能量的降级实现，也给测试用

两者都只输出「像人声」的区间，碎片整理交给 segment.normalize_spans。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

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

    def __init__(
        self, *, threshold: float = 0.5, min_silence_ms: int = 500, model_path: str = "",
    ) -> None:
        self.threshold = threshold
        self.min_silence_ms = min_silence_ms
        self.model_path = model_path
        self._model: Any = None

    def detect(self, pcm: np.ndarray, sample_rate: int) -> list[SpeechSpan]:
        if sample_rate != 16_000:
            raise ValueError("Silero VAD 只接受 16kHz 输入，请先经 decode_to_pcm")

        if pcm.size == 0:
            return []

        from silero_vad_lite import SileroVAD

        if self._model is None:
            if self.model_path and not Path(self.model_path).is_file():
                raise FileNotFoundError(f"VAD ONNX 模型不存在: {self.model_path}")
            self._model = SileroVAD(sample_rate, model_path=self.model_path or None)
        self._model.reset()
        pcm = np.asarray(pcm, dtype=np.float32)
        frame_size = 512
        negative_threshold = max(self.threshold - 0.15, 0.01)
        start: int | None = None
        pending_end: int | None = None
        spans: list[SpeechSpan] = []
        for offset in range(0, pcm.size, frame_size):
            frame = pcm[offset:offset + frame_size]
            if frame.size < frame_size:
                frame = np.pad(frame, (0, frame_size - frame.size))
            probability = self._model.process(frame.tobytes())
            if probability >= self.threshold:
                pending_end = None
                if start is None:
                    start = offset
                    continue
            if start is not None and probability < negative_threshold:
                if pending_end is None:
                    pending_end = offset
                if offset - pending_end >= sample_rate * self.min_silence_ms / 1000:
                    if pending_end > start:
                        spans.append(SpeechSpan(round(start / 16), round(pending_end / 16)))
                    start = pending_end = None
        if start is not None and pcm.size > start:
            spans.append(SpeechSpan(round(start / 16), round(pcm.size / 16)))
        return spans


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

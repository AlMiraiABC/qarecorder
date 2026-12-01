"""Qwen3-ASR 转写与真实词级强制对齐，不估算时间戳。"""

from __future__ import annotations

import math
import unicodedata
from typing import Any

import numpy as np

from .split import Utterance, Word, split_sentences


class Qwen3Asr:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-ASR-1.7B",
        *,
        aligner_name: str = "Qwen/Qwen3-ForcedAligner-0.6B",
        device: str = "cpu",
        compute_type: str = "float32",
        aligner: Any = None,
    ) -> None:
        if compute_type not in {"float32", "float16", "bfloat16"}:
            raise ValueError("Qwen3-ASR compute_type 必须是 float32、float16 或 bfloat16")
        self.model_name = model_name
        self.aligner_name = aligner_name
        self.device = device
        self.compute_type = compute_type
        self._model: Any = None
        self._aligner = aligner

    def _ensure_model(self) -> Any:
        if self._model is None:
            import torch
            from qwen_asr import Qwen3ASRModel

            self._model = Qwen3ASRModel.from_pretrained(
                self.model_name,
                dtype=getattr(torch, self.compute_type),
                device_map=self.device,
                max_inference_batch_size=1,
                max_new_tokens=1024,
                forced_aligner=self.aligner_name if self._aligner is None else None,
                # 6GB 显卡优先留给 ASR；强制对齐在 CPU 上执行。
                forced_aligner_kwargs={"dtype": torch.float32, "device_map": "cpu"},
            )
            if self._aligner is not None:
                # Keep upstream chunking and timestamp offsets for long inputs.
                self._model.forced_aligner = self._aligner
        return self._model

    def transcribe(self, pcm: np.ndarray, sample_rate: int) -> list[Utterance]:
        if sample_rate != 16_000:
            raise ValueError("ASR 只接受 16kHz 输入，请先经 decode_to_pcm")
        if pcm.size == 0:
            return []
        results = self._ensure_model().transcribe(
            audio=(np.asarray(pcm, dtype=np.float32), sample_rate),
            language="Chinese",
            return_time_stamps=True,
        )
        if len(results) != 1:
            raise RuntimeError("Qwen3-ASR 单段输入未返回唯一结果")
        result = results[0]
        if not result.text.strip():
            return []
        return aligned_utterances(result.text, result.time_stamps)


def aligned_utterances(text: str, timestamps: Any) -> list[Utterance]:
    """Validate real alignment and restore punctuation without estimating times."""
    if timestamps is None or not timestamps.items:
        raise RuntimeError("Qwen3-ASR 有文本但缺少强制对齐时间戳")
    words = []
    previous_start = -1
    for item in timestamps.items:
        start, end = float(item.start_time), float(item.end_time)
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end < start:
            raise RuntimeError("Qwen3-ASR 返回无效强制对齐时间戳")
        start_ms, end_ms = round(start * 1000), round(end * 1000)
        if start_ms < previous_start:
            raise RuntimeError("Qwen3-ASR 强制对齐时间戳未按时间排序")
        previous_start = start_ms
        words.append(Word(start_ms=start_ms, end_ms=end_ms, text=item.text))
    # 对齐器去除标点；按原文顺序回填标点，不改变词的真实对齐时间。
    cursor = 0
    restored: list[Word] = []
    for word in words:
        token = word.text
        start = text.find(token, cursor)
        if start < 0 or any(
            not c.isspace() and unicodedata.category(c)[0] not in {"P", "S"}
            for c in text[cursor:start]
        ):
            raise RuntimeError("Qwen3-ASR 原文与强制对齐词不一致")
        end = start + len(token)
        while end < len(text) and (
            text[end].isspace() or unicodedata.category(text[end])[0] in {"P", "S"}
        ):
            end += 1
        restored.append(Word(start_ms=word.start_ms, end_ms=word.end_ms, text=text[cursor:end]))
        cursor = end
    if text[cursor:].strip():
        raise RuntimeError("Qwen3-ASR 强制对齐遗漏识别原文")
    return split_sentences(restored)

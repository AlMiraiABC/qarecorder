"""语音识别。

协议与测试实现（正式 Qwen3-ASR 见 qwen.py）：
- FakeAsr：测试用，按片段时长造结果，不加载模型

约定：输入是单个 VAD 段（16kHz float32 mono），输出时间戳相对该段起点。
绝对时间对齐由 pipeline 负责。
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .split import Utterance


class Asr(Protocol):
    def transcribe(self, pcm: np.ndarray, sample_rate: int) -> list[Utterance]: ...


class FakeAsr:
    """按调用顺序返回预设结果；预设用尽后按片段时长生成占位句。"""

    def __init__(self, responses: list[list[Utterance]] | None = None) -> None:
        self.responses = list(responses or [])
        self.calls: list[int] = []  # 每次调用的样本数，便于断言切片正确

    def transcribe(self, pcm: np.ndarray, sample_rate: int) -> list[Utterance]:
        self.calls.append(int(pcm.size))
        if self.responses:
            return self.responses.pop(0)

        duration_ms = round(len(pcm) / sample_rate * 1000)
        return [Utterance(start_ms=0, end_ms=duration_ms, text=f"片段{len(self.calls)}")]

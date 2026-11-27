"""语音识别。

基线与测试实现（正式 Qwen3-ASR 见 qwen.py）：
- FasterWhisperAsr：Whisper 对比基线，返回词级时间戳后再切句
- FakeAsr：测试用，按片段时长造结果，不加载模型

约定：输入是单个 VAD 段（16kHz float32 mono），输出时间戳相对该段起点。
绝对时间对齐由 pipeline 负责。
"""

from __future__ import annotations

import os
import sys
import sysconfig
from pathlib import Path
from typing import Protocol

import numpy as np

from .split import Utterance, Word, split_sentences


class Asr(Protocol):
    def transcribe(self, pcm: np.ndarray, sample_rate: int) -> list[Utterance]: ...


class FasterWhisperAsr:
    def __init__(
        self,
        model_size: str = "small",
        *,
        device: str = "cpu",
        compute_type: str = "int8",
        language: str = "zh",
        initial_prompt: str | None = "以下是普通话的句子，请使用简体中文。",
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        # 中文场景必须给简体提示：不加时 Whisper 会随机输出繁体
        self.initial_prompt = initial_prompt
        self._model: object | None = None

    def _ensure_model(self) -> object:
        if self._model is None:
            if self.device in {"cuda", "auto"} and sys.platform == "win32":
                # CTranslate2 通过 PATH 查找 CUDA DLL；可选 gpu extra 不安装到系统目录。
                root = Path(sysconfig.get_path("purelib")) / "nvidia"
                paths = os.environ.get("PATH", "").split(os.pathsep)
                for library in ("cublas", "cudnn", "cuda_nvrtc"):
                    directory = str(root / library / "bin")
                    if Path(directory).is_dir() and directory not in paths:
                        paths.insert(0, directory)
                os.environ["PATH"] = os.pathsep.join(paths)

            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_size, device=self.device, compute_type=self.compute_type
            )
        return self._model

    def transcribe(self, pcm: np.ndarray, sample_rate: int) -> list[Utterance]:
        if sample_rate != 16_000:
            raise ValueError("ASR 只接受 16kHz 输入，请先经 decode_to_pcm")
        if pcm.size == 0:
            return []

        model = self._ensure_model()
        raw, _ = model.transcribe(  # type: ignore[attr-defined]
            np.asarray(pcm, dtype=np.float32),
            language=self.language,
            initial_prompt=self.initial_prompt,
            # VAD 已经在上游做过，这里再开一次会把段首尾再削一遍
            vad_filter=False,
            word_timestamps=True,
            condition_on_previous_text=False,
        )

        words: list[Word] = []
        for segment in raw:
            for w in segment.words or []:
                words.append(
                    Word(
                        start_ms=round(float(w.start) * 1000),
                        end_ms=round(float(w.end) * 1000),
                        text=str(w.word),
                    )
                )
        return split_sentences(words)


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

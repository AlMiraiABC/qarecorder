"""Project-local ORT forward adapter for qwen_asr 0.0.6 forced alignment."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from .ort import run_session

MODEL_REPO = "valoomba/Qwen3-ForcedAligner-0.6B-ONNX"
MODEL_REVISION = "261c9ed100c1b18a4a1fbc488e05625dc9a4ae5c"


def artifact_files(quantization: str) -> list[str]:
    if quantization not in {"fp32", "q4"}:
        raise ValueError("ONNX aligner quantization must be fp32 or q4")
    graphs = ["onnx/model.onnx", "onnx/model.onnx_data"] if quantization == "fp32" else ["onnx/model_q4.onnx"]
    return [*graphs,
        "config.json", "preprocessor_config.json", "tokenizer_config.json",
        "tokenizer.json", "special_tokens_map.json", "added_tokens.json",
        "vocab.json", "merges.txt", "chat_template.jinja",
    ]


class _OrtForward:
    """Expose only the CPU tensor forward interface used by the upstream wrapper."""

    def __init__(self, session: Any, config: Any) -> None:
        import torch

        self.session = session
        self.config = config
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.thinker = self

    def __call__(self, **inputs: Any) -> Any:
        import torch

        dtypes = {"tensor(int32)": np.int32, "tensor(int64)": np.int64,
                  "tensor(float)": np.float32}
        feeds = {node.name: inputs[node.name].detach().cpu().numpy().astype(
            dtypes[node.type], copy=False) for node in self.session.get_inputs()}
        logits = run_session(self.session, ["logits"], feeds)[0]
        ids = feeds["input_ids"]
        if (logits.ndim != 3 or logits.shape[:2] != ids.shape or logits.shape[2] < 1
                or logits.dtype != np.float32 or not np.isfinite(logits).all()):
            raise RuntimeError("ONNX aligner returned invalid logits")
        if np.any((ids == self.config.timestamp_token_id).sum(axis=1) == 0):
            raise RuntimeError("ONNX aligner input has no timestamp tokens")
        return SimpleNamespace(logits=torch.from_numpy(logits))


class Qwen3OnnxForcedAligner:
    """Reuse upstream preprocessing/parsing, replacing only model forward with ORT.

    No PyTorch aligner weights or remote model code are loaded. The upstream
    processor still uses CPU torch tensors. Loading is lazy and downloads opt-in.
    """

    def __init__(
        self, *, model_name: str = MODEL_REPO, model_dir: str = "",
        download: bool = False, quantization: str = "fp32",
        providers: list[str] | None = None,
        provider_options: dict[str, dict[str, str]] | None = None,
    ) -> None:
        artifact_files(quantization)
        if model_name != MODEL_REPO:
            raise ValueError(f"Unsupported ONNX aligner repository: {model_name}")
        if not model_dir and not download:
            raise ValueError("Set ASR_ALIGNER_ONNX_DIR or explicitly enable ASR_ALIGNER_ONNX_DOWNLOAD")
        self.model_name, self.model_dir = model_name, model_dir
        self.download, self.quantization = download, quantization
        self.providers = ["CPUExecutionProvider"] if providers is None else list(providers)
        self.provider_options = provider_options or {}
        self._aligner: Any = None

    def _ensure_model(self) -> Any:
        if self._aligner is not None:
            return self._aligner
        import onnxruntime as ort
        from qwen_asr.core.transformers_backend import Qwen3ASRProcessor
        from qwen_asr.inference.qwen3_forced_aligner import (
            Qwen3ForceAlignProcessor,
            Qwen3ForcedAligner,
        )

        directory = Path(self.model_dir)
        if not self.model_dir:
            from huggingface_hub import snapshot_download

            directory = Path(snapshot_download(
                self.model_name, revision=MODEL_REVISION,
                allow_patterns=artifact_files(self.quantization),
            ))
        missing = [name for name in artifact_files(self.quantization) if not (directory / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Incomplete ONNX aligner directory {directory}: {missing}")
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        token, segment = config.get("timestamp_token_id"), config.get("timestamp_segment_time")
        if (config.get("model_type") != "qwen3_asr" or not isinstance(token, int)
                or token < 0 or not isinstance(segment, (int, float))
                or not math.isfinite(segment) or segment <= 0):
            raise ValueError("Unsupported ONNX aligner config")
        if not self.providers or len(set(self.providers)) != len(self.providers):
            raise ValueError("ONNX aligner providers must be nonempty and unique")
        unavailable = set(self.providers) - set(ort.get_available_providers())
        if unavailable:
            raise ValueError(f"Unavailable ONNX aligner providers: {sorted(unavailable)}")
        if set(self.provider_options) - set(self.providers):
            raise ValueError("ONNX aligner options reference an unselected provider")
        if "CUDAExecutionProvider" in self.providers:
            ort.preload_dlls()
        options = ort.SessionOptions()
        if "DmlExecutionProvider" in self.providers:
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if "CPUExecutionProvider" not in self.providers:
            options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        session = ort.InferenceSession(
            str(directory / artifact_files(self.quantization)[0]), sess_options=options,
            providers=self.providers,
            provider_options=[self.provider_options.get(p, {}) for p in self.providers],
            enable_fallback=False,
        )
        session.disable_fallback()
        if session.get_providers() != self.providers:
            raise RuntimeError(f"ONNX aligner provider selection changed: {session.get_providers()}")
        expected = {"input_ids": "tensor(int64)", "attention_mask": "tensor(int64)",
                    "input_features": "tensor(float)", "feature_attention_mask": "tensor(int64)"}
        actual = {node.name: node.type for node in session.get_inputs()}
        if actual.get("feature_attention_mask") == "tensor(int32)":
            expected["feature_attention_mask"] = "tensor(int32)"
        if (actual != expected
                or [(node.name, node.type) for node in session.get_outputs()] != [("logits", "tensor(float)")]):
            raise ValueError("Unsupported ONNX aligner schema")
        processor = Qwen3ASRProcessor.from_pretrained(
            str(directory), local_files_only=True, fix_mistral_regex=True,
        )
        self._aligner = Qwen3ForcedAligner(
            model=_OrtForward(session, SimpleNamespace(**config)), processor=processor,
            aligner_processor=Qwen3ForceAlignProcessor(),
        )
        return self._aligner

    def align(self, audio: Any, text: Any, language: Any) -> Any:
        return self._ensure_model().align(audio=audio, text=text, language=language)

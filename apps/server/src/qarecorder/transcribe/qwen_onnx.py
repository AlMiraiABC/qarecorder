"""ONNX encoder/prefill/step ASR with independently selected forced alignment.

Artifact contract: andrewleech/qwen3-asr-onnx (src/inference.py, prompt.py,
mel.py), published 1.7B revision below. No upstream model code is executed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .ort import run_session
from .qwen import aligned_utterances
from .split import Utterance

MODEL_REPO = "andrewleech/qwen3-asr-1.7b-onnx"
MODEL_REVISION = "df916193ac67e59347769891a21e10d81d12acdd"


def artifact_files(quantization: str) -> list[str]:
    suffix = ".int4" if quantization == "int4" else ""
    return [
        f"{name}{suffix}.onnx" for name in ("encoder", "decoder_init", "decoder_step")
    ] + [
        f"decoder_weights{suffix}.data", "embed_tokens.bin", "config.json",
        "tokenizer.json", "preprocessor_config.json",
    ]


def create_sessions(
    directory: Path, quantization: str, providers: list[str],
    provider_options: dict[str, dict[str, str]],
) -> dict[str, Any]:
    import onnxruntime as ort

    if not providers or len(set(providers)) != len(providers):
        raise ValueError("ONNX providers must be nonempty and unique")
    unavailable = set(providers) - set(ort.get_available_providers())
    if unavailable:
        raise ValueError(f"Unavailable ONNX providers: {sorted(unavailable)}; available: {ort.get_available_providers()}")
    if set(provider_options) - set(providers):
        raise ValueError("ONNX provider options reference an unselected provider")
    if "CUDAExecutionProvider" in providers:
        ort.preload_dlls()
    sessions = {}
    for name, filename in zip(
        ("encoder", "decoder_init", "decoder_step"), artifact_files(quantization)[:3], strict=True
    ):
        options = ort.SessionOptions()
        if "DmlExecutionProvider" in providers:
            # DirectML requires sequential execution with memory patterns disabled.
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        # CPU node placement is permitted only when the operator explicitly lists CPU.
        if "CPUExecutionProvider" not in providers:
            options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        session = ort.InferenceSession(
            str(directory / filename), sess_options=options, providers=providers,
            provider_options=[provider_options.get(p, {}) for p in providers],
            enable_fallback=False,
        )
        session.disable_fallback()
        if session.get_providers() != providers:
            raise RuntimeError(f"ONNX {name} provider selection changed: {session.get_providers()}")
        sessions[name] = session
    return sessions


class Qwen3OnnxAsr:
    def __init__(
        self, *, model_dir: str = "", download: bool = False,
        quantization: str = "fp32", providers: list[str] | None = None,
        provider_options: dict[str, dict[str, str]] | None = None,
        max_new_tokens: int = 1024,
        aligner_name: str = "Qwen/Qwen3-ForcedAligner-0.6B",
        aligner: Any = None,
    ) -> None:
        if quantization not in {"fp32", "int4"}:
            raise ValueError("ONNX quantization must be fp32 or int4")
        if max_new_tokens < 1:
            raise ValueError("ONNX max_new_tokens must be positive")
        if not model_dir and not download:
            raise ValueError("Set ASR_ONNX_DIR or explicitly enable ASR_ONNX_DOWNLOAD")
        self.model_dir = model_dir
        self.download = download
        self.quantization = quantization
        self.providers = ["CPUExecutionProvider"] if providers is None else list(providers)
        self.provider_options = provider_options or {}
        self.max_new_tokens = max_new_tokens
        self.aligner_name = aligner_name
        self._sessions: dict[str, Any] = {}
        self._config: Any = None
        self._embeddings: Any = None
        self._tokenizer: Any = None
        self._extractor: Any = None
        self._aligner: Any = aligner

    def _ensure_model(self) -> None:
        if self._sessions:
            return
        from tokenizers import Tokenizer
        from transformers import WhisperFeatureExtractor

        directory = Path(self.model_dir)
        if not self.model_dir:
            from huggingface_hub import snapshot_download

            directory = Path(snapshot_download(
                MODEL_REPO, revision=MODEL_REVISION,
                allow_patterns=artifact_files(self.quantization),
            ))
        missing = [f for f in artifact_files(self.quantization) if not (directory / f).is_file()]
        if missing:
            raise FileNotFoundError(f"Incomplete ONNX model directory {directory}: {missing}")
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if config.get("model_type") != "qwen3_asr":
            raise ValueError("Unsupported ONNX model config")
        decoder = config["decoder"]
        shape = (decoder["vocab_size"], decoder["hidden_size"])
        dtype = np.dtype(config.get("embed_tokens_dtype", "float32"))
        if dtype not in (np.dtype("float16"), np.dtype("float32")):
            raise ValueError("Unsupported ONNX embedding dtype")
        if (directory / "embed_tokens.bin").stat().st_size != np.prod(shape) * dtype.itemsize:
            raise ValueError("ONNX embedding file size disagrees with config")
        embeddings = np.memmap(directory / "embed_tokens.bin", dtype=dtype, mode="r", shape=shape)
        tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        extractor = WhisperFeatureExtractor.from_pretrained(str(directory), local_files_only=True)
        mel = config["mel"]
        if (extractor.sampling_rate, extractor.n_fft, extractor.hop_length, extractor.feature_size) != (
            16000, mel["n_fft"], mel["hop_length"], mel["n_mels"]
        ) or mel["sample_rate"] != 16000:
            raise ValueError("Inconsistent ONNX mel preprocessing config")
        sessions = create_sessions(directory, self.quantization, self.providers, self.provider_options)
        expected = {
            "encoder": ({"mel"}, {"audio_features"}),
            "decoder_init": ({"input_ids", "position_ids", "audio_features", "audio_offset"},
                             {"logits", "present_keys", "present_values"}),
            "decoder_step": ({"input_embeds", "position_ids", "past_keys", "past_values"},
                             {"logits", "present_keys", "present_values"}),
        }
        for name, session in sessions.items():
            inputs, outputs = expected[name]
            if {i.name for i in session.get_inputs()} != inputs or {o.name for o in session.get_outputs()} != outputs:
                raise ValueError(f"Unsupported ONNX {name} schema (expected published v3 split export)")
        self._config, self._embeddings = config, embeddings
        self._tokenizer, self._extractor = tokenizer, extractor
        self._sessions = sessions

    def _recognize(self, pcm: np.ndarray) -> str:
        self._ensure_model()
        # Use the NumPy implementation explicitly: no ASR torch inference or weights.
        mel = self._extractor._np_extract_fbank_features(pcm[None, :], device="cpu")
        features = run_session(self._sessions["encoder"], ["audio_features"], {"mel": mel.astype(np.float32)})[0]
        if features.ndim != 3 or features.shape[0] != 1 or features.shape[1] < 1:
            raise RuntimeError("ONNX encoder returned invalid audio features")
        prefix = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>"
        suffix = "<|audio_end|><|im_end|>\n<|im_start|>assistant\nlanguage Chinese<asr_text>"
        encode = self._tokenizer.encode
        before = encode(prefix, add_special_tokens=False).ids
        ids = before + [self._config["special_tokens"]["audio_pad_token_id"]] * features.shape[1]
        ids += encode(suffix, add_special_tokens=False).ids
        feeds = {
            "input_ids": np.array([ids], dtype=np.int64),
            "position_ids": np.arange(len(ids), dtype=np.int64)[None, :],
            "audio_features": features,
            "audio_offset": np.array([len(before)], dtype=np.int64),
        }
        outputs = ["logits", "present_keys", "present_values"]
        logits, keys, values = run_session(self._sessions["decoder_init"], outputs, feeds)
        generated: list[int] = []
        eos = self._config["special_tokens"]["eos_token_ids"]
        step_type = next(i.type for i in self._sessions["decoder_step"].get_inputs() if i.name == "input_embeds")
        if step_type not in {"tensor(float)", "tensor(float16)"}:
            raise ValueError(f"Unsupported decoder embedding input: {step_type}")
        dtype = np.float16 if step_type == "tensor(float16)" else np.float32
        for index in range(self.max_new_tokens):
            if not np.isfinite(logits).all():
                raise RuntimeError("ONNX decoder returned nonfinite logits")
            token = int(np.argmax(logits[0, -1]))
            if token in eos:
                return str(self._tokenizer.decode(generated, skip_special_tokens=True)).strip()
            generated.append(token)
            if index + 1 == self.max_new_tokens:
                break
            if token >= self._embeddings.shape[0]:
                raise RuntimeError("ONNX decoder token outside embedding vocabulary")
            logits, keys, values = run_session(self._sessions["decoder_step"], outputs, {
                "input_embeds": np.asarray(self._embeddings[token], dtype=dtype)[None, None, :],
                "position_ids": np.array([[len(ids) + index]], dtype=np.int64),
                "past_keys": keys, "past_values": values,
            })
        raise RuntimeError("ONNX ASR reached token limit without EOS; refusing truncated transcription")

    def transcribe(self, pcm: np.ndarray, sample_rate: int) -> list[Utterance]:
        if sample_rate != 16000:
            raise ValueError("ASR 只接受 16kHz 输入，请先经 decode_to_pcm")
        pcm = np.asarray(pcm, dtype=np.float32)
        if pcm.ndim != 1 or not np.isfinite(pcm).all():
            raise ValueError("ONNX ASR requires finite mono PCM")
        if pcm.size == 0:
            return []
        # Reflect-centered STFT needs more than n_fft/2 samples.
        text = self._recognize(np.pad(pcm, (0, max(0, 201 - pcm.size))))
        if not text:
            return []
        if self._aligner is None:
            import torch
            from qwen_asr import Qwen3ForcedAligner

            self._aligner = Qwen3ForcedAligner.from_pretrained(
                self.aligner_name, dtype=torch.float32, device_map="cpu",
            )
        results = self._aligner.align(audio=(pcm, sample_rate), text=text, language="Chinese")
        if len(results) != 1:
            raise RuntimeError("Qwen3 ForcedAligner 单段输入未返回唯一结果")
        return aligned_utterances(text, results[0])

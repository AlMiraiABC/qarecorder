"""Shared ASR selection for production and both development entrypoints."""

from __future__ import annotations

from ..config import Settings
from .asr import Asr
from .qwen import Qwen3Asr


def create_asr(settings: Settings) -> Asr:
    aligner = None
    if settings.asr_aligner_backend == "onnx":
        from .aligner_onnx import Qwen3OnnxForcedAligner

        aligner = Qwen3OnnxForcedAligner(
            model_name=settings.asr_aligner_onnx_model,
            model_dir=settings.asr_aligner_onnx_dir,
            download=settings.asr_aligner_onnx_download,
            quantization=settings.asr_aligner_onnx_quantization,
            providers=settings.asr_aligner_onnx_providers,
            provider_options=settings.asr_aligner_onnx_provider_options,
        )
    if settings.asr_backend == "pytorch":
        return Qwen3Asr(
            settings.asr_model,
            aligner_name=settings.asr_aligner_model,
            device=settings.asr_device,
            compute_type=settings.asr_compute_type,
            aligner=aligner,
        )
    from .qwen_onnx import Qwen3OnnxAsr

    return Qwen3OnnxAsr(
        model_dir=settings.asr_onnx_dir,
        download=settings.asr_onnx_download,
        quantization=settings.asr_onnx_quantization,
        providers=settings.asr_onnx_providers,
        provider_options=settings.asr_onnx_provider_options,
        max_new_tokens=settings.asr_onnx_max_new_tokens,
        aligner_name=settings.asr_aligner_model,
        aligner=aligner,
    )

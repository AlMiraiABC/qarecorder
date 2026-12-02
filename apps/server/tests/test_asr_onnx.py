"""Tiny executable split ONNX models: no model download or accelerator required."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from tokenizers import Tokenizer, models, pre_tokenizers

from qarecorder.config import Settings
from qarecorder.transcribe import Qwen3Asr, create_asr
from qarecorder.transcribe.qwen_onnx import (
    MODEL_REVISION,
    Qwen3OnnxAsr,
    artifact_files,
    create_sessions,
)


def save_graph(path, inputs, arrays):
    nodes = [helper.make_node("Constant", [], [name], value=numpy_helper.from_array(value))
             for name, value in arrays.items()]
    outputs = [helper.make_tensor_value_info(name, helper.np_dtype_to_tensor_dtype(value.dtype), value.shape)
               for name, value in arrays.items()]
    graph = helper.make_graph(nodes, "tiny_asr", inputs, outputs)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, path)


@pytest.fixture
def model_dir(tmp_path):
    from transformers import WhisperFeatureExtractor

    vocab = {"[UNK]": 0, "你好。": 1, "再见！": 2, "[EOS]": 3}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    WhisperFeatureExtractor(feature_size=128).save_pretrained(tmp_path)
    config = {
        "model_type": "qwen3_asr", "decoder": {"vocab_size": 4, "hidden_size": 2},
        "embed_tokens_dtype": "float16",
        "mel": {"sample_rate": 16000, "n_fft": 400, "hop_length": 160, "n_mels": 128},
        "special_tokens": {"eos_token_ids": [3], "audio_pad_token_id": 0},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "decoder_weights.data").touch()
    np.ones((4, 2), dtype=np.float16).tofile(tmp_path / "embed_tokens.bin")
    value = helper.make_tensor_value_info
    save_graph(tmp_path / "encoder.onnx", [value("mel", TensorProto.FLOAT, [1, 128, "T"])],
               {"audio_features": np.ones((1, 2, 2), dtype=np.float32)})
    cache = np.zeros((1, 1, 1, 1, 2), dtype=np.float32)
    save_graph(tmp_path / "decoder_init.onnx", [
        value("input_ids", TensorProto.INT64, [1, "S"]),
        value("position_ids", TensorProto.INT64, [1, "S"]),
        value("audio_features", TensorProto.FLOAT, [1, 2, 2]),
        value("audio_offset", TensorProto.INT64, [1]),
    ], {"logits": np.array([[[0, 10, 0, 0]]], dtype=np.float32),
        "present_keys": cache, "present_values": cache})
    save_graph(tmp_path / "decoder_step.onnx", [
        value("input_embeds", TensorProto.FLOAT, [1, 1, 2]),
        value("position_ids", TensorProto.INT64, [1, 1]),
        value("past_keys", TensorProto.FLOAT, [1, 1, 1, 1, 2]),
        value("past_values", TensorProto.FLOAT, [1, 1, 1, 1, 2]),
    ], {"logits": np.array([[[0, 0, 0, 10]]], dtype=np.float32),
        "present_keys": cache + 1, "present_values": cache + 2})
    return tmp_path


def test_actual_ort_split_pipeline_and_alignment(model_dir):
    asr = Qwen3OnnxAsr(model_dir=str(model_dir))
    asr._aligner = Mock()
    asr._aligner.align.return_value = [SimpleNamespace(items=[
        SimpleNamespace(text="你好", start_time=0.125, end_time=0.875),
    ])]
    result = asr.transcribe(np.zeros(16000), 16000)
    assert [(u.text, u.start_ms, u.end_ms) for u in result] == [("你好。", 125, 875)]
    assert all(s.get_providers() == ["CPUExecutionProvider"] for s in asr._sessions.values())
    assert asr._embeddings.dtype == np.float16
    assert asr._aligner.align.call_args.kwargs["language"] == "Chinese"
    sessions = asr._sessions.copy()
    asr.transcribe(np.zeros(16000), 16000)
    assert asr._sessions == sessions


def test_generation_limit_does_not_return_partial_transcript(model_dir):
    asr = Qwen3OnnxAsr(model_dir=str(model_dir), max_new_tokens=1)
    with pytest.raises(RuntimeError, match="token limit"):
        asr.transcribe(np.zeros(16000), 16000)
    assert asr._aligner is None


def test_empty_and_invalid_audio_do_not_load_models():
    asr = Qwen3OnnxAsr(model_dir="missing")
    assert asr.transcribe(np.array([]), 16000) == []
    for pcm, rate in [(np.zeros(2), 8000), (np.zeros((2, 2)), 16000),
                      (np.array([np.nan]), 16000)]:
        with pytest.raises(ValueError):
            asr.transcribe(pcm, rate)
    assert not asr._sessions


def test_missing_and_inconsistent_artifacts_fail(model_dir):
    (model_dir / "embed_tokens.bin").write_bytes(b"bad")
    with pytest.raises(ValueError, match="embedding file size"):
        Qwen3OnnxAsr(model_dir=str(model_dir))._ensure_model()
    (model_dir / "decoder_step.onnx").unlink()
    with pytest.raises(FileNotFoundError, match="decoder_step"):
        Qwen3OnnxAsr(model_dir=str(model_dir))._ensure_model()


@pytest.mark.parametrize("providers,options", [
    ([], {}), (["CPUExecutionProvider", "CPUExecutionProvider"], {}),
    (["NotInstalledExecutionProvider"], {}),
    (["CPUExecutionProvider"], {"CUDAExecutionProvider": {}}),
])
def test_provider_validation_never_silently_falls_back(model_dir, providers, options):
    with pytest.raises(ValueError):
        create_sessions(model_dir, "fp32", providers, options)


def test_download_is_opt_in_pinned_and_selective(monkeypatch, model_dir):
    with pytest.raises(ValueError, match="ASR_ONNX_DIR"):
        Qwen3OnnxAsr()
    download = Mock(return_value=str(model_dir))
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    Qwen3OnnxAsr(download=True)._ensure_model()
    assert download.call_args.kwargs == {
        "revision": MODEL_REVISION, "allow_patterns": artifact_files("fp32"),
    }
    assert "decoder_weights.int4.data" in artifact_files("int4")
    assert "decoder_weights.data" not in artifact_files("int4")


def test_factory_preserves_pytorch_default_and_accepts_onnx_env(monkeypatch, model_dir):
    assert isinstance(create_asr(Settings(_env_file=None)), Qwen3Asr)
    monkeypatch.setenv("ASR_BACKEND", "onnx")
    monkeypatch.setenv("ASR_ONNX_DIR", str(model_dir))
    monkeypatch.setenv("ASR_ONNX_PROVIDERS", '["CPUExecutionProvider"]')
    monkeypatch.setenv("ASR_ONNX_PROVIDER_OPTIONS", '{"CPUExecutionProvider":{"arena_extend_strategy":"kSameAsRequested"}}')
    assert isinstance(create_asr(Settings(_env_file=None)), Qwen3OnnxAsr)


@pytest.mark.parametrize("provider", [
    "CUDAExecutionProvider", "OpenVINOExecutionProvider", "ROCMExecutionProvider",
    "MIGraphXExecutionProvider", "DmlExecutionProvider",
])
def test_all_submodels_receive_provider_order_and_options(monkeypatch, model_dir, provider):
    import onnxruntime as ort

    selected = [provider, "CPUExecutionProvider"]
    monkeypatch.setattr(ort, "get_available_providers", lambda: selected)
    session = Mock()
    session.get_providers.return_value = selected
    constructor = Mock(return_value=session)
    monkeypatch.setattr(ort, "InferenceSession", constructor)
    options = {provider: {"device_id": "0"}}
    preload = Mock()
    monkeypatch.setattr(ort, "preload_dlls", preload)
    constructor.side_effect = lambda *args, **kwargs: (
        session if provider != "CUDAExecutionProvider" or preload.called
        else pytest.fail("CUDA DLLs must be loaded before session creation")
    )
    create_sessions(model_dir, "int4", selected, options)
    assert preload.call_count == (1 if provider == "CUDAExecutionProvider" else 0)
    assert [call.args[0] for call in constructor.call_args_list] == [
        str(model_dir / f"{name}.int4.onnx")
        for name in ("encoder", "decoder_init", "decoder_step")
    ]
    for call in constructor.call_args_list:
        assert call.kwargs["providers"] == selected
        assert call.kwargs["provider_options"] == [{"device_id": "0"}, {}]
        assert call.kwargs["enable_fallback"] is False
        session_options = call.kwargs["sess_options"]
        assert session_options.enable_mem_pattern is (provider != "DmlExecutionProvider")
        assert session_options.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL
    assert session.disable_fallback.call_count == 3


def test_provider_initialization_fallback_is_rejected(monkeypatch, model_dir):
    import onnxruntime as ort

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CUDAExecutionProvider"])
    session = Mock()
    session.get_providers.return_value = ["CPUExecutionProvider"]
    monkeypatch.setattr(ort, "InferenceSession", Mock(return_value=session))
    with pytest.raises(RuntimeError, match="provider selection changed"):
        create_sessions(model_dir, "fp32", ["CUDAExecutionProvider"], {})


@pytest.mark.parametrize("provider", ["CUDAExecutionProvider", "CPUExecutionProvider"])
def test_session_run_releases_only_cuda_arena(provider):
    from qarecorder.transcribe.ort import run_session

    session = Mock()
    session.get_providers.return_value = [provider]
    session.get_provider_options.return_value = {provider: {"device_id": "2"}}
    feeds = {"mel": np.zeros((1, 128, 10), dtype=np.float32)}
    assert run_session(session, ["audio_features"], feeds) is session.run.return_value
    args = session.run.call_args.args
    assert args[:2] == (["audio_features"], feeds)
    if provider == "CUDAExecutionProvider":
        assert args[2].get_run_config_entry("memory.enable_memory_arena_shrinkage") == "gpu:2"
    else:
        assert len(args) == 2


def test_numpy_mel_matches_export_reference():
    import librosa
    import torch
    from transformers import WhisperFeatureExtractor

    pcm = np.random.default_rng(123).normal(0, 0.1, 16000).astype(np.float32)
    filters = torch.from_numpy(librosa.filters.mel(sr=16000, n_fft=400, n_mels=128))
    power = torch.stft(torch.from_numpy(pcm), 400, 160, window=torch.hann_window(400),
                       return_complex=True).abs().square()
    reference = (filters @ power).clamp(min=1e-10).log10()
    reference = (torch.maximum(reference, reference.max() - 8) + 4) / 4
    actual = WhisperFeatureExtractor(feature_size=128)._np_extract_fbank_features(pcm[None], "cpu")
    np.testing.assert_allclose(actual[0], reference[:, :-1].numpy(), atol=2e-5)

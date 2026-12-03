"""Execute both aligner artifact selections with real ORT and upstream parsing."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper

from qarecorder.config import Settings
from qarecorder.transcribe.aligner_onnx import (
    MODEL_REVISION,
    Qwen3OnnxForcedAligner,
    artifact_files,
)
from qarecorder.transcribe.factory import create_asr


@pytest.fixture
def aligner_dir(tmp_path, monkeypatch):
    from qwen_asr.core.transformers_backend import Qwen3ASRProcessor
    from transformers import BatchFeature

    for name in set(artifact_files("fp32") + artifact_files("q4")):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "qwen3_asr", "timestamp_token_id": 9, "timestamp_segment_time": 80,
    }))
    value = helper.make_tensor_value_info
    inputs = [value(name, TensorProto.INT64, [1, 6]) for name in ("input_ids", "attention_mask")]
    inputs += [value("input_features", TensorProto.FLOAT, [1, 128, 10]),
               value("feature_attention_mask", TensorProto.INT32, [1, 10])]
    logits = np.zeros((1, 6, 16), dtype=np.float32)
    logits[0, np.arange(6), [0, 2, 5, 0, 6, 10]] = 10
    node = helper.make_node("Constant", [], ["logits"], value=numpy_helper.from_array(logits))
    graph = helper.make_graph([node], "aligner", inputs, [value("logits", TensorProto.FLOAT, [1, 6, 16])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    for name in ("model.onnx", "model_q4.onnx"):
        onnx.save(model, tmp_path / "onnx" / name)
    processor = Mock(return_value=BatchFeature({
        "input_ids": torch.tensor([[1, 9, 9, 1, 9, 9]]),
        "attention_mask": torch.ones((1, 6), dtype=torch.int64),
        "input_features": torch.ones((1, 128, 10)),
        "feature_attention_mask": torch.ones((1, 10), dtype=torch.int64),
    }))
    loader = Mock(return_value=processor)
    monkeypatch.setattr(Qwen3ASRProcessor, "from_pretrained", loader)
    return tmp_path, processor, loader


@pytest.mark.parametrize("quantization", ["fp32", "q4"])
def test_real_ort_forward_reuses_upstream_timestamp_parser(aligner_dir, quantization):
    directory, processor, loader = aligner_dir
    aligner = Qwen3OnnxForcedAligner(model_dir=str(directory), quantization=quantization)
    result = aligner.align(audio=(np.zeros(16000, dtype=np.float32), 16000), text="你好。", language="Chinese")
    assert [(i.text, i.start_time, i.end_time) for i in result[0].items] == [
        ("你", 0.16, 0.4), ("好", 0.48, 0.8),
    ]
    assert processor.call_args.kwargs["text"] == ["<|audio_start|><|audio_pad|><|audio_end|>你<timestamp><timestamp>好<timestamp><timestamp>"]
    assert loader.call_args.kwargs == {"local_files_only": True, "fix_mistral_regex": True}
    assert aligner._aligner.model.session.get_providers() == ["CPUExecutionProvider"]
    aligner.align(audio=(np.zeros(16000), 16000), text="你好", language="Chinese")
    assert loader.call_count == 1


@pytest.mark.parametrize("quantization", ["fp32", "q4"])
def test_pinned_opt_in_download(monkeypatch, aligner_dir, quantization):
    directory, _, _ = aligner_dir
    with pytest.raises(ValueError, match="ASR_ALIGNER_ONNX_DIR"):
        Qwen3OnnxForcedAligner()
    download = Mock(return_value=str(directory))
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    Qwen3OnnxForcedAligner(download=True, quantization=quantization)._ensure_model()
    assert download.call_args.kwargs == {"revision": MODEL_REVISION, "allow_patterns": artifact_files(quantization)}
    assert ("onnx/model.onnx_data" in artifact_files(quantization)) == (quantization == "fp32")


@pytest.mark.parametrize("providers,options", [
    ([], {}), (["CPUExecutionProvider"] * 2, {}), (["UnavailableProvider"], {}),
    (["CPUExecutionProvider"], {"CUDAExecutionProvider": {}}),
])
def test_provider_errors_do_not_fall_back(aligner_dir, providers, options):
    with pytest.raises(ValueError):
        Qwen3OnnxForcedAligner(model_dir=str(aligner_dir[0]), providers=providers,
                               provider_options=options)._ensure_model()


def test_incomplete_model_and_invalid_config_fail(aligner_dir):
    directory, _, _ = aligner_dir
    (directory / "onnx" / "model.onnx_data").unlink()
    with pytest.raises(FileNotFoundError, match=r"model\.onnx_data"):
        Qwen3OnnxForcedAligner(model_dir=str(directory))._ensure_model()
    (directory / "config.json").write_text('{}')
    with pytest.raises(ValueError, match="config"):
        Qwen3OnnxForcedAligner(model_dir=str(directory), quantization="q4")._ensure_model()


@pytest.mark.parametrize("asr_backend", ["onnx", "pytorch"])
def test_factory_selects_aligner_independently(asr_backend):
    settings = Settings(_env_file=None, asr_backend=asr_backend, asr_onnx_dir="asr",
                        asr_aligner_backend="onnx", asr_aligner_onnx_dir="aligner",
                        asr_aligner_onnx_quantization="q4")
    asr = create_asr(settings)
    assert isinstance(asr._aligner, Qwen3OnnxForcedAligner)
    assert asr._aligner.quantization == "q4"


def test_pytorch_asr_injects_adapter_without_loading_torch_aligner(monkeypatch):
    from qarecorder.transcribe.qwen import Qwen3Asr

    adapter = Mock()
    model = Mock()
    loader = Mock(return_value=model)
    monkeypatch.setattr("qwen_asr.Qwen3ASRModel.from_pretrained", loader)
    asr = Qwen3Asr(aligner=adapter)
    assert asr._ensure_model() is model
    assert loader.call_args.kwargs["forced_aligner"] is None
    assert model.forced_aligner is adapter


@pytest.mark.parametrize("provider", ["CUDAExecutionProvider", "DmlExecutionProvider"])
def test_provider_options_and_initialization_fallback(aligner_dir, monkeypatch, provider):
    import onnxruntime as ort

    directory, _, _ = aligner_dir
    monkeypatch.setattr(ort, "get_available_providers", lambda: [provider])
    session = Mock()
    session.get_providers.return_value = ["CPUExecutionProvider"]
    preload = Mock()
    monkeypatch.setattr(ort, "preload_dlls", preload)
    constructor = Mock(side_effect=lambda *args, **kwargs: (
        session if provider != "CUDAExecutionProvider" or preload.called
        else pytest.fail("CUDA DLLs must be loaded before session creation")
    ))
    monkeypatch.setattr(ort, "InferenceSession", constructor)
    with pytest.raises(RuntimeError, match="provider selection changed"):
        Qwen3OnnxForcedAligner(model_dir=str(directory), providers=[provider],
                              provider_options={provider: {"device_id": "0"}})._ensure_model()
    assert preload.call_count == (1 if provider == "CUDAExecutionProvider" else 0)
    options = constructor.call_args.kwargs
    assert options["providers"] == [provider]
    assert options["provider_options"] == [{"device_id": "0"}]
    assert options["enable_fallback"] is False
    assert options["sess_options"].get_session_config_entry("session.disable_cpu_ep_fallback") == "1"
    assert options["sess_options"].enable_mem_pattern is (provider != "DmlExecutionProvider")
    session.disable_fallback.assert_called_once()


def test_nonfinite_logits_are_rejected(aligner_dir, monkeypatch):
    directory, _, _ = aligner_dir
    aligner = Qwen3OnnxForcedAligner(model_dir=str(directory))
    session = aligner._ensure_model().model.session
    monkeypatch.setattr(session, "run", lambda *_: [np.full((1, 6, 16), np.nan, dtype=np.float32)])
    with pytest.raises(RuntimeError, match="invalid logits"):
        aligner.align(audio=(np.zeros(16000), 16000), text="你好", language="Chinese")


def test_wrong_graph_schema_is_rejected(aligner_dir):
    directory, _, _ = aligner_dir
    path = directory / "onnx" / "model_q4.onnx"
    model = onnx.load(path)
    model.graph.input[0].name = "unexpected_ids"
    onnx.save(model, path)
    with pytest.raises(ValueError, match="schema"):
        Qwen3OnnxForcedAligner(model_dir=str(directory), quantization="q4")._ensure_model()


@pytest.mark.parametrize("quantization", ["int4", "fp16", ""])
def test_unknown_quantization_is_rejected(quantization):
    with pytest.raises(ValueError, match="quantization"):
        Qwen3OnnxForcedAligner(model_dir="unused", quantization=quantization)


def test_no_timestamp_tokens_fail_visibly(aligner_dir):
    directory, processor, _ = aligner_dir
    processor.return_value["input_ids"][:] = 1
    with pytest.raises(RuntimeError, match="no timestamp"):
        Qwen3OnnxForcedAligner(model_dir=str(directory)).align(
            audio=(np.zeros(16000), 16000), text="你好", language="Chinese")

@pytest.mark.parametrize("device_type", ["GPU", "NPU"])
def test_aligner_uses_plugin_devices_without_constructor_override(aligner_dir, monkeypatch, device_type):
    import sys
    import onnxruntime as ort

    from qarecorder.transcribe import ort as shared_ort

    provider = "OpenVINOExecutionProvider"
    plugin = SimpleNamespace(get_library_path=lambda: "plugin.dll", get_ep_name=lambda: provider)
    monkeypatch.setitem(sys.modules, "onnxruntime_ep_openvino", plugin)
    monkeypatch.setattr(shared_ort, "_registered_runtimes", [])
    registration = Mock()
    monkeypatch.setattr(ort, "register_execution_provider_library", registration)
    monkeypatch.setattr(ort, "get_available_providers", lambda: [provider])
    device = SimpleNamespace(ep_name=provider, ep_metadata={"ov_device": device_type})
    monkeypatch.setattr(ort, "get_ep_devices", lambda: [device])
    options = Mock()
    monkeypatch.setattr(ort, "SessionOptions", Mock(return_value=options))
    session = Mock()
    session.get_providers.return_value = [provider]
    session.get_inputs.return_value = [SimpleNamespace(name=name, type=dtype) for name, dtype in {
        "input_ids": "tensor(int64)", "attention_mask": "tensor(int64)",
        "input_features": "tensor(float)", "feature_attention_mask": "tensor(int32)",
    }.items()]
    session.get_outputs.return_value = [SimpleNamespace(name="logits", type="tensor(float)")]
    constructor = Mock(return_value=session)
    monkeypatch.setattr(ort, "InferenceSession", constructor)
    aligner = Qwen3OnnxForcedAligner(
        model_dir=str(aligner_dir[0]), providers=[provider],
        provider_options={provider: {"device_type": device_type, "load_config": "{}"}},
    )
    aligner._ensure_model()
    aligner._ensure_model()
    registration.assert_called_once_with("openvino_ep", "plugin.dll")
    constructor.assert_called_once()
    assert "providers" not in constructor.call_args.kwargs
    assert "provider_options" not in constructor.call_args.kwargs
    assert constructor.call_args.kwargs["enable_fallback"] is False
    options.add_provider_for_devices.assert_called_once_with([device], {"load_config": "{}"})
    session.disable_fallback.assert_called_once()

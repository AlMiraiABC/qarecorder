"""GPU 配置和 Windows 可选运行库加载，不需要真实显卡。"""

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from qarecorder.transcribe import FasterWhisperAsr
from qarecorder.transcribe import asr as asr_module


@pytest.mark.parametrize("device", ["cuda", "auto", "cpu"])
def test_windows_cuda_libraries_are_discovered(monkeypatch, tmp_path, device):
    import faster_whisper

    for library in ("cublas", "cudnn", "cuda_nvrtc"):
        (tmp_path / "nvidia" / library / "bin").mkdir(parents=True)
    monkeypatch.setattr(asr_module.sys, "platform", "win32")
    monkeypatch.setattr(asr_module.sysconfig, "get_path", lambda _: str(tmp_path))
    monkeypatch.setenv("PATH", "existing-path")
    model = Mock()
    constructor = Mock(return_value=model)
    monkeypatch.setattr(faster_whisper, "WhisperModel", constructor)

    asr = FasterWhisperAsr(device=device, compute_type="float16")
    assert asr._ensure_model() is model
    paths = os.environ["PATH"].split(os.pathsep)
    for library in ("cublas", "cudnn", "cuda_nvrtc"):
        assert (str(tmp_path / "nvidia" / library / "bin") in paths) == (device != "cpu")
    assert "existing-path" in paths
    constructor.assert_called_once_with("small", device=device, compute_type="float16")
    assert asr._ensure_model() is model
    assert os.environ["PATH"].split(os.pathsep) == paths


def test_local_entry_uses_asr_environment(monkeypatch):
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "dev_local.py"
    spec = importlib.util.spec_from_file_location("dev_local_gpu_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("ASR_DEVICE", "cuda")
    monkeypatch.setenv("ASR_COMPUTE_TYPE", "float16")
    monkeypatch.setattr(
        module, "FastEmbedEmbedder", lambda _: SimpleNamespace(model_id="test", dim=3)
    )
    app, workers = module.build_app()
    assert app.state.res.asr.device == "cuda"
    assert app.state.res.asr.compute_type == "float16"
    assert workers[0].asr is app.state.res.asr

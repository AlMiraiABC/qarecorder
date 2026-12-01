"""????? GPU ???????????"""

from pathlib import Path
from types import SimpleNamespace


def test_local_entry_uses_asr_environment(monkeypatch):
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "dev_local.py"
    spec = importlib.util.spec_from_file_location("dev_local_gpu_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    settings_class = module.Settings
    monkeypatch.setattr(
        module, "Settings",
        lambda **kwargs: settings_class(
            _env_file=None, asr_backend="pytorch", asr_aligner_backend="pytorch", **kwargs
        ),
    )
    monkeypatch.setenv("ASR_DEVICE", "cuda")
    monkeypatch.setenv("ASR_COMPUTE_TYPE", "float16")
    monkeypatch.setattr(
        module, "FastEmbedEmbedder", lambda _: SimpleNamespace(model_id="test", dim=3)
    )
    app, workers = module.build_app()
    assert app.state.res.asr.device == "cuda"
    assert app.state.res.asr.compute_type == "float16"
    assert workers[0].asr is app.state.res.asr

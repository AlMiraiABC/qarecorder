"""Mock-only plugin setup tests; no model or accelerator is required."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from qarecorder.transcribe import ort as shared_ort
from qarecorder.transcribe.qwen_onnx import create_sessions

OPENVINO = "OpenVINOExecutionProvider"
CPU = "CPUExecutionProvider"


@pytest.fixture
def plugin_runtime(monkeypatch):
    plugin = SimpleNamespace(
        get_library_path=Mock(return_value="openvino_plugin.dll"),
        get_ep_name=Mock(return_value=OPENVINO),
    )
    devices = [SimpleNamespace(ep_name=name, ep_metadata=metadata) for name, metadata in [
        (OPENVINO, {"ov_device": "CPU"}),
        (OPENVINO, {"ov_device": "GPU"}),
        (OPENVINO, {"ov_device": "NPU"}),
        ("OtherExecutionProvider", {"ov_device": "GPU"}),
        (OPENVINO, {}),
    ]]
    runtime = SimpleNamespace(
        register_execution_provider_library=Mock(),
        get_ep_devices=Mock(return_value=devices),
        get_available_providers=Mock(return_value=[OPENVINO, CPU]),
        SessionOptions=Mock(side_effect=Mock),
        InferenceSession=Mock(),
    )
    runtime.InferenceSession.return_value.get_providers.return_value = [OPENVINO]
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    monkeypatch.setitem(sys.modules, "onnxruntime_ep_openvino", plugin)
    monkeypatch.setattr(shared_ort, "_registered_runtimes", [])
    return runtime, plugin, devices


@pytest.mark.parametrize("device_type", ["GPU", "NPU"])
def test_split_sessions_select_only_matching_plugin_device(plugin_runtime, device_type):
    runtime, plugin, devices = plugin_runtime
    runtime.get_available_providers.return_value = [CPU]
    values = {OPENVINO: {"device_type": device_type, "load_config": "{}"}}
    create_sessions(Path("unused"), "fp32", [OPENVINO], values)
    create_sessions(Path("unused"), "int4", [OPENVINO], values)
    runtime.register_execution_provider_library.assert_called_once_with("openvino_ep", "openvino_plugin.dll")
    plugin.get_library_path.assert_called_once()
    assert runtime.InferenceSession.call_count == 6
    for call in runtime.InferenceSession.call_args_list:
        assert "providers" not in call.kwargs
        assert "provider_options" not in call.kwargs
        assert call.kwargs["enable_fallback"] is False
        options = call.kwargs["sess_options"]
        options.add_provider_for_devices.assert_called_once_with(
            [devices[1 if device_type == "GPU" else 2]], {"load_config": "{}"},
        )
        options.add_session_config_entry.assert_called_once_with("session.disable_cpu_ep_fallback", "1")
    assert values[OPENVINO]["device_type"] == device_type


def test_registration_is_serialized_and_failure_can_retry(plugin_runtime):
    runtime, _, _ = plugin_runtime
    runtime.register_execution_provider_library.side_effect = [RuntimeError("registration failed"), None]
    values = {OPENVINO: {"device_type": "GPU"}}
    with pytest.raises(RuntimeError, match="registration failed"):
        shared_ort.prepare_providers(runtime, [OPENVINO], values)
    runtime.InferenceSession.assert_not_called()
    with ThreadPoolExecutor(max_workers=8) as executor:
        selections = list(executor.map(
            lambda _: shared_ort.prepare_providers(runtime, [OPENVINO], values), range(16),
        ))
    assert runtime.register_execution_provider_library.call_count == 2
    assert all(selection == selections[0] for selection in selections)


def test_missing_device_can_retry_without_reregistering(plugin_runtime):
    runtime, _, devices = plugin_runtime
    runtime.get_ep_devices.return_value = [devices[0], devices[3], devices[4]]
    values = {OPENVINO: {"device_type": "GPU"}}
    with pytest.raises(RuntimeError, match="No OpenVINO GPU device"):
        create_sessions(Path("unused"), "fp32", [OPENVINO], values)
    runtime.InferenceSession.assert_not_called()
    runtime.get_ep_devices.return_value = devices
    create_sessions(Path("unused"), "fp32", [OPENVINO], values)
    runtime.register_execution_provider_library.assert_called_once()


@pytest.mark.parametrize("device_type", [None, "AUTO", "GPU.0", "gpu"])
def test_invalid_device_does_not_register_or_fall_back(plugin_runtime, device_type):
    runtime, _, _ = plugin_runtime
    with pytest.raises(ValueError, match="device_type"):
        create_sessions(Path("unused"), "fp32", [OPENVINO], {OPENVINO: {"device_type": device_type}})
    runtime.register_execution_provider_library.assert_not_called()
    runtime.InferenceSession.assert_not_called()


def test_missing_plugin_is_not_replaced_with_legacy_provider(plugin_runtime, monkeypatch):
    runtime, _, _ = plugin_runtime
    monkeypatch.setitem(sys.modules, "onnxruntime_ep_openvino", None)
    with pytest.raises(ModuleNotFoundError):
        create_sessions(Path("unused"), "fp32", [OPENVINO], {OPENVINO: {"device_type": "GPU"}})
    runtime.InferenceSession.assert_not_called()


@pytest.mark.parametrize("selected", [[OPENVINO, CPU], [CPU, OPENVINO]])
def test_mixed_provider_priority_is_kept_in_session_options(plugin_runtime, selected):
    runtime, _, _ = plugin_runtime
    runtime.InferenceSession.return_value.get_providers.return_value = selected
    values = {OPENVINO: {"device_type": "NPU"}, CPU: {"arena_extend_strategy": "kSameAsRequested"}}
    devices = shared_ort.prepare_providers(runtime, selected, values)
    shared_ort.create_session(runtime, "unused.onnx", selected, values, devices)
    options = runtime.InferenceSession.call_args.kwargs["sess_options"]
    assert [call[0] for call in options.method_calls] == [
        "add_provider_for_devices" if name == OPENVINO else "add_provider" for name in selected
    ]
    options.add_provider.assert_called_once_with(CPU, values[CPU])


def test_plugin_session_provider_change_is_rejected(plugin_runtime):
    runtime, _, _ = plugin_runtime
    runtime.InferenceSession.return_value.get_providers.return_value = [CPU]
    with pytest.raises(RuntimeError, match="provider selection changed"):
        create_sessions(Path("unused"), "fp32", [OPENVINO], {OPENVINO: {"device_type": "NPU"}})
    runtime.InferenceSession.return_value.disable_fallback.assert_called_once()


def test_session_failure_is_propagated_without_cpu_retry(plugin_runtime):
    runtime, _, _ = plugin_runtime
    runtime.InferenceSession.side_effect = RuntimeError("device compilation failed")
    with pytest.raises(RuntimeError, match="device compilation failed"):
        create_sessions(Path("unused"), "fp32", [OPENVINO], {OPENVINO: {"device_type": "GPU"}})
    assert runtime.InferenceSession.call_count == 1

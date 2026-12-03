"""Shared ONNX Runtime execution for the speech models."""

from __future__ import annotations

from threading import Lock
from typing import Any

import numpy as np

_OPENVINO = "OpenVINOExecutionProvider"
_openvino_lock = Lock()
_registered_runtimes: list[Any] = []


def prepare_providers(
    ort: Any, providers: list[str], provider_options: dict[str, dict[str, str]],
) -> list[Any] | None:
    """Validate explicit selection and register the OpenVINO plugin once per runtime."""
    if not providers or len(set(providers)) != len(providers):
        raise ValueError("ONNX providers must be nonempty and unique")
    if set(provider_options) - set(providers):
        raise ValueError("ONNX provider options reference an unselected provider")
    devices = None
    if _OPENVINO in providers:
        device_type = provider_options.get(_OPENVINO, {}).get("device_type")
        if device_type not in {"CPU", "GPU", "NPU"}:
            raise ValueError("OpenVINO device_type must explicitly select CPU, GPU or NPU")
        import onnxruntime_ep_openvino as openvino_ep

        with _openvino_lock:
            if not any(runtime is ort for runtime in _registered_runtimes):
                ort.register_execution_provider_library("openvino_ep", openvino_ep.get_library_path())
                # Failed registrations must remain retryable; never unregister live sessions.
                _registered_runtimes.append(ort)
        ep_name = openvino_ep.get_ep_name()
        if ep_name != _OPENVINO:
            raise RuntimeError(f"Unexpected OpenVINO plugin provider name: {ep_name}")
        devices = [device for device in ort.get_ep_devices()
                   if device.ep_name == ep_name and device.ep_metadata.get("ov_device") == device_type]
        if not devices:
            raise RuntimeError(f"No OpenVINO {device_type} device found")
    # Plugin availability is established by enumeration, not the legacy built-in EP list.
    legacy_providers = set(providers) - ({_OPENVINO} if devices is not None else set())
    unavailable = legacy_providers - set(ort.get_available_providers())
    if unavailable:
        raise ValueError(f"Unavailable ONNX providers: {sorted(unavailable)}; available: {ort.get_available_providers()}")
    if "CUDAExecutionProvider" in providers:
        ort.preload_dlls()
    return devices


def create_session(
    ort: Any, path: str, providers: list[str],
    provider_options: dict[str, dict[str, str]], devices: list[Any] | None,
) -> Any:
    """Build a session without overriding V2 device selection or allowing fallback."""
    options = ort.SessionOptions()
    if "DmlExecutionProvider" in providers:
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if "CPUExecutionProvider" not in providers:
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    kwargs: dict[str, Any] = {"sess_options": options, "enable_fallback": False}
    if devices is not None:
        # Constructor providers take precedence over SessionOptions, discarding V2 devices.
        # Put every EP in SessionOptions to preserve mixed-provider priority instead.
        for provider in providers:
            values = dict(provider_options.get(provider, {}))
            if provider == _OPENVINO:
                values.pop("device_type", None)
                options.add_provider_for_devices(devices, values)
            else:
                options.add_provider(provider, values)
    else:
        kwargs["providers"] = providers
        kwargs["provider_options"] = [provider_options.get(p, {}) for p in providers]
    session = ort.InferenceSession(path, **kwargs)
    session.disable_fallback()
    if session.get_providers() != providers:
        raise RuntimeError(f"ONNX provider selection changed: {session.get_providers()}")
    return session


def run_session(
    session: Any, outputs: list[str], feeds: dict[str, np.ndarray[Any, Any]],
) -> Any:
    if "CUDAExecutionProvider" not in session.get_providers():
        return session.run(outputs, feeds)
    import onnxruntime as ort

    device = session.get_provider_options()["CUDAExecutionProvider"]["device_id"]
    options = ort.RunOptions()
    # Four independent arenas otherwise retain each graph's peak allocation.
    options.add_run_config_entry("memory.enable_memory_arena_shrinkage", f"gpu:{device}")
    return session.run(outputs, feeds, options)

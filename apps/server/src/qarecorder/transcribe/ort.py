"""Shared ONNX Runtime execution for the speech models."""

from __future__ import annotations

from typing import Any

import numpy as np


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

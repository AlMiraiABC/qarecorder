"""波形降采样。

客户端画波形只需要每个像素列上的幅度包络，不需要原始采样点。
一次解码整段音频开销不小（15 分钟录音约 1 秒），所以结果按固定分辨率缓存，
客户端要不同桶数时从缓存重采样，而不是重新解码。
"""

from __future__ import annotations

import numpy as np

# 缓存用的固定分辨率：足够画满屏宽度，也足够重采样到更小的值
CACHE_BUCKETS = 2000


def compute_envelope(pcm: np.ndarray, buckets: int) -> tuple[list[float], list[float]]:
    """返回 (peaks, rms)，均为 0..1 的浮点列表。"""
    if pcm.size == 0 or buckets <= 0:
        return [], []

    n = min(buckets, pcm.size)
    segments = np.array_split(np.abs(pcm), n)

    peaks = [float(np.max(seg)) if seg.size else 0.0 for seg in segments]
    rms = [float(np.sqrt(np.mean(np.square(seg)))) if seg.size else 0.0 for seg in segments]

    # 归一化到 0..1，避免不同录音电平导致波形一门高、一门贴地
    peak_max = max(peaks, default=0.0)
    if peak_max > 0:
        peaks = [min(1.0, p / peak_max) for p in peaks]
    rms_max = max(rms, default=0.0)
    if rms_max > 0:
        rms = [min(1.0, r / rms_max) for r in rms]

    return peaks, rms


def resample(values: list[float], target: int) -> list[float]:
    """把已有包络降到 target 桶。每段取最大值，保留峰值特征。"""
    if target <= 0 or not values:
        return []
    if target >= len(values):
        return list(values)

    out: list[float] = []
    arr = np.asarray(values, dtype=np.float32)
    for chunk in np.array_split(arr, target):
        out.append(float(np.max(chunk)) if chunk.size else 0.0)
    return out

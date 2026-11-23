"""音频解码归一。

无论输入是 wav / mp3 / m4a / opus，统一产出 16kHz / 单声道 / float32 的 PCM。
后续 VAD、ASR、切片都只认这一种格式。

用 PyAV 解码：它自带 ffmpeg 绑定，不需要外部 ffmpeg 可执行文件，
容器头解析、重采样、声道混合都由 libav 负责。
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

import av
import numpy as np

TARGET_RATE = 16_000


class DecodeError(RuntimeError):
    """输入无法解码，或解码后没有音频数据。"""


def decode_to_pcm(
    source: str | Path | BinaryIO,
    *,
    target_rate: int = TARGET_RATE,
) -> np.ndarray:
    """解码为单声道 float32，值域 [-1, 1]。

    返回整段 PCM。长录音（几小时）会占用大量内存，生产者请用
    `iter_pcm_windows` 按窗口处理。
    """
    chunks = [chunk for _, chunk in iter_pcm_windows(source, target_rate=target_rate, window_ms=None)]
    if not chunks:
        raise DecodeError("解码后没有音频数据")
    pcm = np.concatenate(chunks).astype(np.float32, copy=False)
    return np.clip(pcm, -1.0, 1.0)


def _open(source: str | Path | BinaryIO) -> av.container.InputContainer:
    try:
        # 流式转写要解码两遍，同一个 BytesIO 会被读空；能 seek 就回到开头
        seek = getattr(source, "seek", None)
        if seek is not None and not isinstance(source, (str, Path)):
            seek(0)
        return av.open(source, mode="r")
    except (av.error.FFmpegError, OSError, ValueError) as exc:
        raise DecodeError(f"无法打开音频：{exc}") from exc


def iter_pcm_windows(
    source: str | Path | BinaryIO,
    *,
    target_rate: int = TARGET_RATE,
    window_ms: int | None = 60_000,
    step_ms: int | None = None,
) -> Iterator[tuple[int, np.ndarray]]:
    """按窗口流式解码，产出 `(窗口起始毫秒, pcm)`。

    `window_ms=None` 表示整段一次性产出（等价于旧行为）。
    `step_ms` 小于 `window_ms` 时窗口重叠：跨缝的音频段因此总能在某个窗口里完整出现。
    省略 `step_ms` 即首尾相接、不重叠。

    为什么需要它：1 小时 16kHz 单声道 float32 是 230 MB，8 小时接近 2 GB。
    整段解码在长录音上会直接把进程撑爆，所以生产路径按窗口读。
    窗口只影响一次解码的内存峰值，不影响时间轴——偏移按累计采样数算。
    """
    container = _open(source)
    win = None if window_ms is None else max(1, int(target_rate * window_ms / 1000))
    if win is None:
        step = 0
    else:
        step = win if step_ms is None else max(1, int(target_rate * step_ms / 1000))

    buffer = np.zeros(0, dtype=np.float32)
    incoming: list[np.ndarray] = []
    incoming_size = 0
    buf_start = 0  # buffer[0] 的绝对采样下标
    total = 0  # 已解码的绝对采样数
    next_start = 0  # 下一个窗口的绝对起点

    def _ms(sample: int) -> int:
        return round(sample * 1000 / target_rate)

    def _append(frame: av.AudioFrame) -> None:
        nonlocal incoming_size
        arr = _frame_to_array(frame)
        if arr.size:
            incoming.append(arr)
            incoming_size += arr.size

    def _flush() -> None:
        """把新解码的帧合并进 buffer。

        逐帧 concatenate 是 O(n^2)：17 分钟录音要复制几十 GB 的内存。
        按窗口批量合并，复制总量与录音长度成线性。
        """
        nonlocal buffer, incoming, incoming_size
        if incoming:
            parts = [buffer, *incoming] if buffer.size else list(incoming)
            buffer = parts[0] if len(parts) == 1 else np.concatenate(parts)
            incoming = []
            incoming_size = 0

    def _available() -> int:
        """当前已解码、尚未丢弃的采样数（含还没合并进 buffer 的）。"""
        return buffer.size + incoming_size

    try:
        if not container.streams.audio:
            raise DecodeError("容器中没有音频流")

        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=target_rate)

        def _ready() -> Iterator[tuple[int, np.ndarray]]:
            nonlocal next_start, buffer, buf_start
            while win is not None and next_start + win <= total:
                lo = next_start - buf_start
                yield _ms(next_start), buffer[lo : lo + win].copy()
                next_start += step
                drop = next_start - buf_start
                if drop > 0:
                    buffer = buffer[drop:]
                    buf_start += drop

        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                _append(out)
            if win is not None and _available() < next_start + win:
                continue
            _flush()
            total = buf_start + buffer.size
            yield from _ready()

        for out in resampler.resample(None):
            _append(out)
        _flush()
        total = buf_start + buffer.size
        yield from _ready()

        if win is None:
            if buffer.size:
                yield _ms(buf_start), buffer.copy()
        else:
            # 尾部不足一个窗口的部分也要产出，否则最后几秒会丢
            while next_start < total:
                lo = next_start - buf_start
                if lo >= buffer.size:
                    break
                yield _ms(next_start), buffer[lo:].copy()
                next_start += step
    finally:
        container.close()

    if total == 0:
        raise DecodeError("解码后没有音频数据")


def _frame_to_array(frame: av.AudioFrame) -> np.ndarray:
    data = frame.to_ndarray()
    # fltp 等平面格式是 (声道, 采样数)，这里已是单声道，压平成 1 维
    return np.asarray(data, dtype=np.float32).reshape(-1)


def audio_duration_ms(source: str | Path | BinaryIO) -> int | None:
    """只读容器头取时长，不解码。取不到返回 None。"""
    container = None
    try:
        container = _open(source)
        if not container.streams.audio:
            return None
        stream = container.streams.audio[0]
        if stream.duration is None or stream.time_base is None:
            return None
        # duration 是时间基单位（音频通常是 1/sample_rate），不是秒
        return round(float(stream.duration * stream.time_base) * 1000)
    except DecodeError:
        return None
    finally:
        if container is not None:
            container.close()


def duration_ms(pcm: np.ndarray, sample_rate: int = TARGET_RATE) -> int:
    return round(len(pcm) / sample_rate * 1000)

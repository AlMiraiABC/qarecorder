"""转写管线：PCM → VAD → 分段 → 逐段 ASR → 相对音频源的毫秒偏移。

只做纯计算，不碰数据库与对象存储。绝对时间的换算在入库层完成：
    absolute = audio_source.absolute_start_datetime + audio_start_ms

这样管线可以被单测完全覆盖，不需要任何外部服务。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

from qarecorder.audio import (
    SAMPLE_RATE,
    Segment,
    SpeechSpan,
    Vad,
    VadParams,
    audio_duration_ms,
    decode_to_pcm,
    iter_pcm_windows,
    normalize_spans,
)

from .asr import Asr

# 窗口要大于最长段，段才不会跨窗口被截断
STREAM_WINDOW_MS = 60_000

# 短于这个时长就走整段解码：结果与逐窗口解码存在毫秒级差异
# （自适应阈值按窗口统计、帧栅格随窗口起点移动），
# 而这些差异会改变分段边界，进而影响 CER 基线。
# 30 分钟 PCM 约 115 MB，整段解码可接受；超过就流式，避免长录音 OOM。
INLINE_LIMIT_MS = 30 * 60_000


def transcribe_audio(
    source: str | Path | BinaryIO,
    *,
    vad: Vad,
    asr: Asr,
    params: VadParams | None = None,
    inline_limit_ms: int = INLINE_LIMIT_MS,
) -> list[SttDraft]:
    """按录音长度选择解码方式。

    短录音整段解码，长录音流式——两者的分段边界可能差几十毫秒，
    所以只在必要时切换，避免短录音的评测基线无故漂移。
    """
    duration = audio_duration_ms(source)
    if duration is None or duration <= inline_limit_ms:
        return transcribe_pcm(
            decode_to_pcm(source, target_rate=SAMPLE_RATE),
            SAMPLE_RATE,
            vad=vad,
            asr=asr,
            params=params,
        )
    return transcribe_stream(source, vad=vad, asr=asr, params=params)


@dataclass(frozen=True)
class SttDraft:
    """一条待入库的转写，时间相对音频源起点。"""

    text: str
    audio_start_ms: int
    audio_end_ms: int
    speaker_label: str | None = None


def slice_pcm(
    pcm: np.ndarray, *, start_ms: int, end_ms: int, sample_rate: int
) -> np.ndarray:
    start = max(0, int(start_ms * sample_rate / 1000))
    end = max(start, min(len(pcm), int(end_ms * sample_rate / 1000)))
    return pcm[start:end]


def transcribe_pcm(
    pcm: np.ndarray,
    sample_rate: int,
    *,
    vad: Vad,
    asr: Asr,
    params: VadParams | None = None,
) -> list[SttDraft]:
    if pcm.size == 0:
        return []

    total_ms = round(len(pcm) / sample_rate * 1000)
    spans = vad.detect(pcm, sample_rate)
    segments = normalize_spans(spans, total_ms=total_ms, params=params)

    drafts: list[SttDraft] = []
    for segment in segments:
        chunk = slice_pcm(
            pcm, start_ms=segment.start_ms, end_ms=segment.end_ms, sample_rate=sample_rate
        )
        drafts.extend(_drafts_for_segment(segment, chunk, sample_rate=sample_rate, asr=asr))

    return drafts


def transcribe_stream(
    source: str | Path | BinaryIO,
    *,
    vad: Vad,
    asr: Asr,
    params: VadParams | None = None,
    window_ms: int | None = None,
) -> list[SttDraft]:
    """流式转写：两遍解码，内存峰值只与窗口大小有关。

    第一遍只跑 VAD 收集人声区间（PCM 用完即丢），
    第二遍再按段切 PCM 送 ASR。

    为什么要两遍：VAD 需要跨窗口的全局视角（碎片合并、超长切分都依赖
    相邻区间的关系），而 ASR 只需要单段 PCM。一遍做完就得把整段 PCM 留着。
    解码两次的代价远小于把几小时的音频留在内存里。

    第二遍的窗口重叠一个最长段长度，这样任何段都会在某个窗口里完整出现，
    不会在接缝处被截断。
    """
    resolved = params or VadParams()
    max_span_ms = resolved.max_segment_ms + 2 * resolved.pad_ms
    # 窗口取三个最长段：步长 = 窗口 − 2×最长段 = 一个最长段 > 0，
    # 且保证任何段都能在某个窗口里以「不触边」的方式完整出现
    win_ms = window_ms or max(3 * max_span_ms, STREAM_WINDOW_MS)
    step_ms = win_ms - 2 * max_span_ms
    if step_ms <= 0:
        raise ValueError("window_ms 必须大于 2 倍 (max_segment_ms + 2 * pad_ms)")

    raw_spans: list[SpeechSpan] = []
    total_ms = 0

    def _collect(start_ms: int, pcm: np.ndarray, *, is_last: bool) -> None:
        nonlocal total_ms
        win_end = start_ms + round(len(pcm) / SAMPLE_RATE * 1000)
        total_ms = max(total_ms, win_end)
        for span in vad.detect(pcm, SAMPLE_RATE):
            abs_start = span.start_ms + start_ms
            abs_end = span.end_ms + start_ms
            # 触边的段可能被窗口截断，丢掉——重叠窗口里会出现完整的那一份。
            # 文件首尾是例外：那里本来就是边界。
            if abs_start != 0 and abs_start <= start_ms:
                continue
            if not is_last and abs_end >= win_end:
                continue
            raw_spans.append(SpeechSpan(start_ms=abs_start, end_ms=abs_end))

    # 留一个窗口的前瞻：只有最后一个窗口才知道右边界是不是文件末尾
    previous: tuple[int, np.ndarray] | None = None
    for start_ms, pcm in iter_pcm_windows(source, window_ms=win_ms, step_ms=step_ms):
        if previous is not None:
            _collect(previous[0], previous[1], is_last=False)
        previous = (start_ms, pcm)
    if previous is not None:
        _collect(previous[0], previous[1], is_last=True)

    segments = normalize_spans(raw_spans, total_ms=total_ms, params=resolved)
    if not segments:
        return []

    drafts: list[SttDraft] = []
    done = [False] * len(segments)
    remaining = len(segments)
    for start_ms, pcm in iter_pcm_windows(source, window_ms=win_ms, step_ms=step_ms):
        win_end = start_ms + round(len(pcm) / SAMPLE_RATE * 1000)
        for index, segment in enumerate(segments):
            if done[index]:
                continue
            if segment.start_ms < start_ms or segment.end_ms > win_end:
                continue
            chunk = slice_pcm(
                pcm,
                start_ms=segment.start_ms - start_ms,
                end_ms=segment.end_ms - start_ms,
                sample_rate=SAMPLE_RATE,
            )
            drafts.extend(
                _drafts_for_segment(segment, chunk, sample_rate=SAMPLE_RATE, asr=asr)
            )
            done[index] = True
            remaining -= 1
        if remaining == 0:
            break

    if remaining:
        # 走到这里说明窗口参数覆盖不了某些段，属于实现缺陷而不是数据问题
        raise RuntimeError(f"有 {remaining} 个段未被任何窗口完整覆盖")

    drafts.sort(key=lambda d: (d.audio_start_ms, d.audio_end_ms))
    return drafts


def _drafts_for_segment(
    segment: Segment, chunk: np.ndarray, *, sample_rate: int, asr: Asr
) -> list[SttDraft]:
    if chunk.size == 0:
        return []
    return [
        _to_draft(segment, utterance.start_ms, utterance.end_ms, utterance.text)
        for utterance in asr.transcribe(chunk, sample_rate)
    ]


def _to_draft(segment: Segment, start_ms: int, end_ms: int, text: str) -> SttDraft:
    """把段内相对时间换算成音频源内的相对时间，并钳制在段边界内。"""
    absolute_start = segment.start_ms + max(0, start_ms)
    absolute_end = segment.start_ms + max(start_ms, end_ms)
    absolute_end = min(absolute_end, segment.end_ms)
    return SttDraft(
        text=text,
        audio_start_ms=absolute_start,
        audio_end_ms=max(absolute_start, absolute_end),
    )

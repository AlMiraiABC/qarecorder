"""人声段规范化。

VAD 输出的是「哪些帧像人声」，直接送 ASR 会有三个问题：
- 碎片化：一句话被切成几段
- 首尾截断：起止正好卡在字上
- 超长：一段几分钟，超出 ASR 上下文

这里统一处理成入库与转写都能直接用的段。

关于 min_silence_ms = 500：实测中文口语在逗号处的停顿可达 480ms，
用常见的 300ms 阈值会把「可以，不过得先确认预算范围」切成两段。
VAD 段的粒度不必是句级——它只是 ASR 的上下文窗口，
真正的按句切分由 ASR 的词时间戳与标点完成。所以这里宁可保守。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SpeechSpan:
    """VAD 原始输出，单位毫秒。"""

    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class Segment:
    start_ms: int
    end_ms: int

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


@dataclass(frozen=True)
class VadParams:
    min_speech_ms: int = 250
    # 大于 2 * pad_ms，因此默认参数下 padding 不会让相邻段重叠
    min_silence_ms: int = 500
    pad_ms: int = 200
    max_segment_ms: int = 30_000


def _drop_short(spans: list[SpeechSpan], min_speech_ms: int) -> list[SpeechSpan]:
    return [s for s in spans if s.end_ms - s.start_ms >= min_speech_ms]


def _merge_close(spans: list[SpeechSpan], min_silence_ms: int) -> list[SpeechSpan]:
    """间隔小于阈值视为同一句话的停顿，合并。"""
    if not spans:
        return []
    ordered = sorted(spans, key=lambda s: s.start_ms)
    merged = [ordered[0]]
    for span in ordered[1:]:
        last = merged[-1]
        if span.start_ms - last.end_ms < min_silence_ms:
            merged[-1] = SpeechSpan(last.start_ms, max(last.end_ms, span.end_ms))
        else:
            merged.append(span)
    return merged


def _apply_padding(
    spans: list[SpeechSpan], pad_ms: int, total_ms: int
) -> list[SpeechSpan]:
    out = []
    for span in spans:
        start = max(0, span.start_ms - pad_ms)
        end = min(total_ms, span.end_ms + pad_ms)
        if end > start:
            out.append(SpeechSpan(start, end))
    return out


def _split_long(span: SpeechSpan, max_segment_ms: int) -> list[SpeechSpan]:
    """按上限等分。没有内部静音信息时等分是唯一不引入偏差的做法。"""
    duration = span.end_ms - span.start_ms
    if duration <= max_segment_ms:
        return [span]

    parts = -(-duration // max_segment_ms)  # 向上取整
    step = -(-duration // parts)
    out = []
    cursor = span.start_ms
    while cursor < span.end_ms:
        end = min(cursor + step, span.end_ms)
        out.append(SpeechSpan(cursor, end))
        cursor = end
    return out


def normalize_spans(
    spans: list[SpeechSpan],
    *,
    total_ms: int,
    params: VadParams | None = None,
) -> list[Segment]:
    """把 VAD 原始区间整理成可转写的段。"""
    params = params or VadParams()

    kept = _drop_short(spans, params.min_speech_ms)
    merged = _merge_close(kept, params.min_silence_ms)
    padded = _apply_padding(merged, params.pad_ms, total_ms)

    fragments: list[SpeechSpan] = []
    for span in padded:
        fragments.extend(_split_long(span, params.max_segment_ms))

    return [Segment(start_ms=s.start_ms, end_ms=s.end_ms) for s in fragments]

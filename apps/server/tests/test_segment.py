"""人声段规范化的纯逻辑测试。

这块参数最容易写错，且错了不会报错只会让下游变差，所以覆盖要细。
"""

from __future__ import annotations

import itertools

from qarecorder.audio import Segment, SpeechSpan, VadParams, normalize_spans

TOTAL = 60_000


def _spans(*pairs: tuple[int, int]) -> list[SpeechSpan]:
    return [SpeechSpan(a, b) for a, b in pairs]


def test_drops_span_shorter_than_min_speech() -> None:
    result = normalize_spans(_spans((1000, 1200)), total_ms=TOTAL)

    assert result == []


def test_keeps_span_at_min_speech_boundary() -> None:
    result = normalize_spans(_spans((1000, 1250)), total_ms=TOTAL)

    assert len(result) == 1
    assert result[0].duration_ms == 250 + 2 * 200


def test_merges_gap_shorter_than_min_silence() -> None:
    result = normalize_spans(_spans((1000, 2000), (2200, 3000)), total_ms=TOTAL)

    assert len(result) == 1
    assert result[0] == Segment(800, 3200)


def test_keeps_gap_at_min_silence_boundary_split() -> None:
    # 间隔 600ms >= 500ms，视为两句话
    result = normalize_spans(_spans((1000, 2000), (2600, 3600)), total_ms=TOTAL)

    assert len(result) == 2


def test_padding_applied_on_both_sides() -> None:
    result = normalize_spans(_spans((5000, 6000)), total_ms=TOTAL)

    assert result[0].start_ms == 4800
    assert result[0].end_ms == 6200


def test_padding_does_not_overlap_at_default_params() -> None:
    """min_silence(500) > 2 * pad(400)，所以默认参数下相邻段不会重叠。"""
    result = normalize_spans(_spans((1000, 2000), (2600, 3600)), total_ms=TOTAL)

    assert result[0].end_ms < result[1].start_ms


def test_padding_may_overlap_when_threshold_below_double_pad() -> None:
    """把静音阈值调到小于 2*pad 时才会重叠——这是参数选择的副作用，不是默认行为。"""
    params = VadParams(min_silence_ms=300)
    result = normalize_spans(
        _spans((1000, 2000), (2300, 3300)), total_ms=TOTAL, params=params
    )

    assert result[0].end_ms > result[1].start_ms


def test_padding_clamped_to_audio_bounds() -> None:
    result = normalize_spans(_spans((50, 800), (TOTAL - 300, TOTAL - 10)), total_ms=TOTAL)

    assert result[0].start_ms == 0
    assert result[-1].end_ms == TOTAL


def test_merges_gap_just_below_threshold() -> None:
    # 间隔 499ms < 500ms，应合并
    result = normalize_spans(_spans((1000, 2000), (2499, 3500)), total_ms=TOTAL)

    assert len(result) == 1


def test_long_span_is_split_within_limit() -> None:
    params = VadParams(pad_ms=0)
    result = normalize_spans(_spans((0, 75_000)), total_ms=75_000, params=params)

    assert len(result) == 3
    assert all(seg.duration_ms <= params.max_segment_ms for seg in result)
    # 拆分后应连续覆盖原区间
    assert result[0].start_ms == 0
    assert result[-1].end_ms == 75_000
    for prev, nxt in itertools.pairwise(result):
        assert prev.end_ms == nxt.start_ms


def test_span_exactly_at_limit_not_split() -> None:
    params = VadParams(pad_ms=0)
    result = normalize_spans(_spans((0, 30_000)), total_ms=TOTAL, params=params)

    assert len(result) == 1


def test_unsorted_input_is_ordered() -> None:
    result = normalize_spans(_spans((9000, 10_000), (1000, 2000)), total_ms=TOTAL)

    assert result[0].start_ms < result[1].start_ms


def test_empty_input_returns_empty() -> None:
    assert normalize_spans([], total_ms=TOTAL) == []


def test_overlapping_input_spans_are_merged() -> None:
    result = normalize_spans(_spans((1000, 3000), (2000, 4000)), total_ms=TOTAL)

    assert len(result) == 1
    assert result[0] == Segment(800, 4200)


def test_custom_params_respected() -> None:
    params = VadParams(min_speech_ms=100, min_silence_ms=1000, pad_ms=0, max_segment_ms=60_000)
    # 间隔正好 1000ms，合并条件是「严格小于」，因此不合并
    result = normalize_spans(_spans((1000, 1150), (2150, 2400)), total_ms=TOTAL, params=params)
    assert len(result) == 2

    # 同样输入在默认参数（min_silence=300）下会合并成一段
    merged = normalize_spans(_spans((1000, 1150), (2150, 2400)), total_ms=TOTAL)
    assert len(merged) == 1

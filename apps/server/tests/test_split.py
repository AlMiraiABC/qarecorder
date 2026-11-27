"""切句规则。参数来自 Spike 的真实语音验证。"""

from __future__ import annotations

from qarecorder.transcribe import Utterance, Word, split_sentences


def _w(start: int, end: int, text: str) -> Word:
    return Word(start_ms=start, end_ms=end, text=text)


def test_same_start_aligned_sentences_are_merged_without_losing_text() -> None:
    result = split_sentences([
        _w(100, 100, "嗯。"), _w(100, 100, "好！"),
        _w(100, 400, "继续。"), _w(500, 800, "下一句。"),
    ])
    assert result == [
        Utterance(start_ms=100, end_ms=400, text="嗯。好！继续。"),
        Utterance(start_ms=500, end_ms=800, text="下一句。"),
    ]


def test_empty_returns_empty() -> None:
    assert split_sentences([]) == []


def test_splits_on_sentence_end_punctuation() -> None:
    words = [_w(0, 500, "第一句。"), _w(600, 1000, "第二句。")]

    result = split_sentences(words)

    assert [u.text for u in result] == ["第一句。", "第二句。"]
    assert [u.start_ms for u in result] == [0, 600]
    assert [u.end_ms for u in result] == [500, 1000]


def test_comma_does_not_split() -> None:
    """中文逗号极密集，按它切会把一句话拆碎，后续全部错位。"""
    words = [_w(0, 200, "可以，"), _w(600, 1000, "不过得先确认预算范围。")]

    result = split_sentences(words)

    assert len(result) == 1
    assert result[0].text == "可以，不过得先确认预算范围。"


def test_pause_splits_without_punctuation() -> None:
    words = [_w(0, 500, "没有标点"), _w(1500, 2000, "停顿够长")]

    result = split_sentences(words)

    assert len(result) == 2
    assert result[0].text == "没有标点"
    assert result[1].text == "停顿够长"


def test_short_pause_does_not_split() -> None:
    words = [_w(0, 500, "紧挨着"), _w(700, 1000, "继续说完")]

    result = split_sentences(words)

    assert len(result) == 1


def test_pause_threshold_boundary() -> None:
    # 间隔正好 800ms，条件为 >=，应切
    at_boundary = [_w(0, 500, "甲"), _w(1300, 1800, "乙")]
    assert len(split_sentences(at_boundary)) == 2

    # 799ms 不切
    below = [_w(0, 500, "甲"), _w(1299, 1800, "乙")]
    assert len(split_sentences(below)) == 1


def test_last_word_always_closes_a_sentence() -> None:
    words = [_w(0, 500, "结尾没有标点")]

    result = split_sentences(words)

    assert len(result) == 1
    assert result[0].text == "结尾没有标点"


def test_whitespace_only_group_dropped() -> None:
    words = [_w(0, 100, "  "), _w(200, 600, "真正的内容。")]

    result = split_sentences(words)

    assert [u.text for u in result] == ["真正的内容。"]


def test_utterance_span_covers_first_to_last_word() -> None:
    words = [_w(120, 300, "前半"), _w(320, 700, "后半。")]

    result = split_sentences(words)

    assert result[0].start_ms == 120
    assert result[0].end_ms == 700


def test_duration_property() -> None:
    assert Utterance(start_ms=100, end_ms=400, text="x").duration_ms == 300

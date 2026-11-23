"""时间意图解析的用例。

全部用固定的 `now`，不用真实时间：这类解析一旦有「今天/本周」的相对运算，
用真实时间写断言必然会在某些日子莫名失败。
"""

from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pytest

from qarecorder.retrieval.timeparse import parse_time_intent

SH = ZoneInfo("Asia/Shanghai")
# 2026-11-23 是周一（本地时间 10:00）
NOW = datetime(2026, 11, 23, 10, 0, tzinfo=SH)


def rng(query: str, *, now: datetime = NOW, tz: ZoneInfo = SH) -> tuple[datetime, datetime] | None:
    intent = parse_time_intent(query, now=now, tz=tz)
    return intent.as_range() if intent else None


def local(day: int, month: int = 11, hour: int = 0) -> datetime:
    return datetime(2026, month, day, hour, tzinfo=SH)


def test_today_is_local_day_not_utc_day() -> None:
    start, end = rng("今天的会议")  # type: ignore[misc]

    # 北京时间 11-23 00:00 == UTC 11-22 16:00
    assert start == local(23).astimezone(UTC)
    assert end == local(24).astimezone(UTC)
    assert start.astimezone(SH).date().isoformat() == "2026-11-23"


def test_yesterday_and_before_yesterday() -> None:
    assert rng("昨天说了什么") == (  # type: ignore[misc]
        local(22).astimezone(UTC),
        local(23).astimezone(UTC),
    )
    assert rng("前天的预算") == (  # type: ignore[misc]
        local(21).astimezone(UTC),
        local(22).astimezone(UTC),
    )


def test_last_wednesday() -> None:
    # 2026-11-23 是周一，上周三 = 11-18
    start, end = rng("上周三说的预算")  # type: ignore[misc]

    assert start.astimezone(SH).date().isoformat() == "2026-11-18"
    assert end - start == __import__("datetime").timedelta(days=1)


def test_this_week_sunday_crosses_week_boundary() -> None:
    # 本周日 = 11-29；用 isoweekday==7 的「日」验证周日算到本周而不是下周
    start, _ = rng("这周日")  # type: ignore[misc]

    assert start.astimezone(SH).date().isoformat() == "2026-11-29"


def test_weekday_without_prefix_means_this_week() -> None:
    start, _ = rng("周五之前给我出稿")  # type: ignore[misc]

    assert start.astimezone(SH).date().isoformat() == "2026-11-27"


def test_whole_week_and_whole_month() -> None:
    week_start, week_end = rng("上周的会议")  # type: ignore[misc]
    assert week_start.astimezone(SH).date().isoformat() == "2026-11-16"
    assert week_end.astimezone(SH).date().isoformat() == "2026-11-23"

    month_start, month_end = rng("上个月的预算")  # type: ignore[misc]
    assert month_start.astimezone(SH).date().isoformat() == "2026-10-01"
    assert month_end.astimezone(SH).date().isoformat() == "2026-11-01"


def test_recent_days_includes_today() -> None:
    start, end = rng("最近3天的记录")  # type: ignore[misc]

    assert start.astimezone(SH).date().isoformat() == "2026-11-21"
    assert end.astimezone(SH).date().isoformat() == "2026-11-24"


def test_recent_with_chinese_numeral() -> None:
    start, _ = rng("近两周说过什么")  # type: ignore[misc]

    assert start.astimezone(SH).date().isoformat() == "2026-11-16"


def test_explicit_date_beats_relative_words() -> None:
    start, _ = rng("2026-11-05 那天的预算")  # type: ignore[misc]

    assert start.astimezone(SH).date().isoformat() == "2026-11-05"


def test_month_day_without_year_uses_current_year() -> None:
    start, _ = rng("11月5日提到的方案")  # type: ignore[misc]

    assert start.astimezone(SH).date().isoformat() == "2026-11-05"


def test_invalid_date_returns_none_instead_of_raising() -> None:
    assert rng("2月30日说的") is None


def test_no_time_expression_returns_none() -> None:
    assert rng("预算多少钱") is None
    assert rng("技术方案谁来做") is None


def test_absurd_recent_range_is_rejected() -> None:
    # 防止「最近 99999 天」把区间撑成全表扫描
    assert rng("最近99999天的记录") is None


def test_timezone_affects_bounds() -> None:
    utc_now = NOW.astimezone(UTC)
    sh_start, _ = rng("今天", now=utc_now, tz=SH)  # type: ignore[misc]
    utc_start, _ = rng("今天", now=utc_now, tz=UTC)  # type: ignore[misc]

    assert sh_start != utc_start
    assert sh_start == local(23).astimezone(UTC)
    # UTC 时区下「今天」是 11-23 00:00Z，与北京时区差 8 小时
    assert utc_start == datetime(2026, 11, 23, tzinfo=UTC)


@pytest.mark.parametrize(
    ("query", "expected_day"),
    [
        ("礼拜二", "2026-11-24"),
        ("下周三", "2026-12-02"),
        ("上个星期五", "2026-11-20"),
    ],
)
def test_weekday_variants(query: str, expected_day: str) -> None:
    start, _ = rng(query)  # type: ignore[misc]

    assert start.astimezone(SH).date().isoformat() == expected_day


def test_label_and_matched_are_reported() -> None:
    intent = parse_time_intent("上周三说的预算", now=NOW, tz=SH)

    assert intent is not None
    assert intent.matched == "上周三"
    assert intent.label == "上周三"

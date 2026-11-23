"""中文时间意图解析。

问题：「上周三说的预算」这种问句要能用，而现在检索必须显式传 `from` / `to`。

这里只做**规则解析**，不猜：认不出来就返回 None，让检索退回无时间限制，
而不是把「上周」误解成某个具体区间后给出错误答案。规则覆盖不了的口语表达
（「上次开会」「前阵子」）由后续的 LLM 改写补，不在这里硬撑。

区间一律按用户时区的**自然日/自然周/自然月**取半开区间 `[start, end)`，
最后转成 UTC：库里存的是 UTC，本地时区的「昨天」在 UTC 上会跨两天。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta, tzinfo

_WEEKDAY = {
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "日": 7,
    "天": 7,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
}

_CN_NUM = {
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}

_DAY_WORDS = {"今天": 0, "今日": 0, "昨天": -1, "昨日": -1, "前天": -2, "明天": 1}
_WEEK_PREFIX = {
    "上": -1,
    "上个": -1,
    "上上": -2,
    "这": 0,
    "这个": 0,
    "本": 0,
    "下": 1,
    "下个": 1,
}
_MONTH_PREFIX = {"上": -1, "上个": -1, "上上": -2, "这": 0, "这个": 0, "本": 0, "下": 1, "下个": 1}

_RE_DATE = re.compile(r"(?P<y>\d{4})[-/年](?P<m>\d{1,2})[-/月](?P<d>\d{1,2})日?")
_RE_MONTH_DAY = re.compile(r"(?P<m>\d{1,2})月(?P<d>\d{1,2})[日号]")
_RE_WEEKDAY = re.compile(r"(?P<prefix>上上个|上个|上|这个|这|本|下个|下)?(?:周|星期|礼拜)(?P<wd>[一二三四五六日天1-7])")
_RE_WEEK = re.compile(r"(?P<prefix>上上个|上个|上|这个|这|本|下个|下)(?:周|星期|礼拜)(?![一二三四五六日天1-7])")
_RE_MONTH = re.compile(r"(?P<prefix>上上个|上个|上|这个|这|本|下个|下)个?月(?![日号])")
_RE_RECENT = re.compile(r"(?:最近|近|过去)\s*(?P<n>\d+|[一二两三四五六七八九十]+)\s*(?P<unit>天|日|周|个?星期|个?月)")
_RE_YEAR = re.compile(r"(?P<which>今年|去年|前年)")


@dataclass(frozen=True)
class TimeIntent:
    """解析结果。start/end 是 UTC 的 aware datetime，半开区间。"""

    start: datetime
    end: datetime
    label: str
    matched: str

    def as_range(self) -> tuple[datetime, datetime]:
        return self.start, self.end


def _to_cn_int(text: str) -> int | None:
    if text.isdigit():
        return int(text)
    if text == "十":
        return 10
    if text.startswith("十"):
        return 10 + _CN_NUM.get(text[1:], 0)
    if text.endswith("十"):
        return _CN_NUM.get(text[:-1], 0) * 10
    if len(text) == 2 and text[1] == "十":
        return _CN_NUM.get(text[0], 0) * 10
    total = 0
    for char in text:
        if char not in _CN_NUM:
            return None
        total = total * 10 + _CN_NUM[char]
    return total or None


def _day_bounds(day: date, tz: tzinfo) -> tuple[datetime, datetime]:
    start = datetime.combine(day, time.min, tzinfo=tz)
    end = datetime.combine(day + timedelta(days=1), time.min, tzinfo=tz)
    return start.astimezone(UTC), end.astimezone(UTC)


def _week_start(day: date, offset_weeks: int) -> date:
    monday = day - timedelta(days=day.isoweekday() - 1)
    return monday + timedelta(weeks=offset_weeks)


def _month_start(day: date, offset_months: int) -> date:
    index = day.year * 12 + (day.month - 1) + offset_months
    return date(index // 12, index % 12 + 1, 1)


def parse_time_intent(
    query: str, *, now: datetime, tz: tzinfo, max_recent_days: int = 365
) -> TimeIntent | None:
    """从问句里抽出时间区间。认不出来返回 None。

    `now` 必须带时区；本地日期由 `now` 换算到 `tz` 后取，不能用 UTC 日期——
    北京时间凌晨问「昨天」，UTC 还停在更早一天。
    """
    if not query:
        return None
    local_now = now.astimezone(tz)
    today = local_now.date()

    match = _RE_DATE.search(query)
    if match:
        try:
            day = date(int(match.group("y")), int(match.group("m")), int(match.group("d")))
        except ValueError:
            return None
        start, end = _day_bounds(day, tz)
        return TimeIntent(start, end, label=day.isoformat(), matched=match.group(0))

    match = _RE_MONTH_DAY.search(query)
    if match:
        try:
            day = date(today.year, int(match.group("m")), int(match.group("d")))
        except ValueError:
            return None
        start, end = _day_bounds(day, tz)
        return TimeIntent(start, end, label=day.isoformat(), matched=match.group(0))

    for word, delta in _DAY_WORDS.items():
        if word in query:
            day = today + timedelta(days=delta)
            start, end = _day_bounds(day, tz)
            return TimeIntent(start, end, label=word, matched=word)

    match = _RE_WEEKDAY.search(query)
    if match:
        weekday = _WEEKDAY[match.group("wd")]
        weeks = _WEEK_PREFIX.get(match.group("prefix") or "这", 0)
        monday = _week_start(today, weeks)
        day = monday + timedelta(days=weekday - 1)
        start, end = _day_bounds(day, tz)
        return TimeIntent(start, end, label=match.group(0), matched=match.group(0))

    match = _RE_WEEK.search(query)
    if match:
        weeks = _WEEK_PREFIX[match.group("prefix")]
        monday = _week_start(today, weeks)
        start = datetime.combine(monday, time.min, tzinfo=tz).astimezone(UTC)
        end = datetime.combine(monday + timedelta(days=7), time.min, tzinfo=tz).astimezone(UTC)
        return TimeIntent(start, end, label=match.group(0), matched=match.group(0))

    match = _RE_MONTH.search(query)
    if match:
        months = _MONTH_PREFIX[match.group("prefix")]
        first = _month_start(today, months)
        nxt = _month_start(today, months + 1)
        start = datetime.combine(first, time.min, tzinfo=tz).astimezone(UTC)
        end = datetime.combine(nxt, time.min, tzinfo=tz).astimezone(UTC)
        return TimeIntent(start, end, label=match.group(0), matched=match.group(0))

    match = _RE_RECENT.search(query)
    if match:
        count = _to_cn_int(match.group("n"))
        if not count or count <= 0:
            return None
        unit = match.group("unit")
        if "月" in unit:
            first = _month_start(today, -(count - 1))
            nxt = _month_start(today, 1)
        elif "周" in unit or "星期" in unit:
            first = _week_start(today, 0) - timedelta(weeks=count - 1)
            nxt = _week_start(today, 0) + timedelta(weeks=1)
        else:
            first = today - timedelta(days=count - 1)
            nxt = today + timedelta(days=1)
        if (nxt - first).days > max_recent_days:
            return None
        start = datetime.combine(first, time.min, tzinfo=tz).astimezone(UTC)
        end = datetime.combine(nxt, time.min, tzinfo=tz).astimezone(UTC)
        return TimeIntent(start, end, label=match.group(0), matched=match.group(0))

    match = _RE_YEAR.search(query)
    if match:
        which = match.group("which")
        years_back = {"今年": 0, "去年": 1, "前年": 2}[which]
        first = date(today.year - years_back, 1, 1)
        start = datetime.combine(first, time.min, tzinfo=tz).astimezone(UTC)
        end = datetime.combine(
            date(first.year + 1, 1, 1), time.min, tzinfo=tz
        ).astimezone(UTC)
        return TimeIntent(start, end, label=which, matched=match.group(0))

    return None

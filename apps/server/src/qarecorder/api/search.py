"""语义检索。

返回的是片段列表而不是答案：生成答案需要 LLM，且必须过「引用强制」校验（见
docs/server/knowledgebase.md）。没有模型时就返回片段，是设计里写明的降级路径，
不是临时凑数。

顺序按相关度降序：问「预算多少」时第一条就该是讲预算的那句，而不是时间上最早的那句。

每条命中都带 `audioSourceId` 与毫秒偏移，客户端拿它去 playback + Range 请求就能
直接听到这句话——检索结果可核对，这是「无引用断言为 0」在检索层的前置条件。
"""

from __future__ import annotations

from datetime import UTC, datetime, tzinfo
from typing import Annotated, Any
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

from qarecorder.retrieval.timeparse import parse_time_intent

from .deps import CurrentUserDep
from .errors import AppError
from .transcript import TranscriptOut

router = APIRouter(tags=["search"])


class ApiModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class SearchRequest(ApiModel):
    query: str = Field(min_length=1, max_length=500)
    from_: str | None = Field(default=None, alias="from")
    to: str | None = None
    speaker_ids: list[int] | None = None
    top_k: int = Field(default=8, ge=1, le=50)


class TranscriptHit(TranscriptOut):
    score: float
    # 命中来源：vector（语义）、term（术语精确匹配）、both
    source: str = "vector"


class AppliedRange(ApiModel):
    # 不用 "from"/"to" 作字段名：它们既是 Python 关键字又与 query 参数重名，
    # 在序列化层绕开比在三个地方做特殊处理更省事
    range_start: datetime
    range_end: datetime
    label: str


class SearchResponse(ApiModel):
    items: list[TranscriptHit]
    # 从问句里解析出的时间范围；显式传了 from/to 时原样回传，都没给则为 null
    applied_range: AppliedRange | None = None


def _res(request: Request) -> Any:
    return request.app.state.res


ResDep = Annotated[Any, Depends(_res)]


@router.post("/v1/search", response_model=SearchResponse)
async def search(
    payload: SearchRequest, request: Request, user: CurrentUserDep, res: ResDep
) -> SearchResponse:
    service = getattr(res, "search", None)
    if service is None:
        raise AppError(
            501,
            "检索未启用",
            "当前未配置文本向量模型；设置 embedding_model 后可用",
        )

    from_ = _parse_time(payload.from_, "from")
    to = _parse_time(payload.to, "to")
    if from_ is not None and to is not None and from_ >= to:
        raise AppError(400, "时间区间非法", "from 必须早于 to")

    applied: AppliedRange | None = None
    if from_ is not None or to is not None:
        applied = AppliedRange(
            range_start=from_ or datetime.min.replace(tzinfo=UTC),
            range_end=to or datetime.max.replace(tzinfo=UTC),
            label="请求指定",
        )
    else:
        intent = parse_time_intent(
            payload.query, now=datetime.now(UTC), tz=_user_zone(request)
        )
        if intent is not None:
            from_, to = intent.as_range()
            applied = AppliedRange(
                range_start=from_, range_end=to, label=intent.matched
            )

    hits = await service.search(
        user_id=user.user_id,
        query=payload.query,
        from_=from_,
        to=to,
        speaker_ids=payload.speaker_ids,
        top_k=payload.top_k,
    )
    return SearchResponse(
        items=[
            TranscriptHit(
                id=hit.item.id,
                text=hit.item.text,
                absolute_start_date_time=hit.item.absolute_start,
                absolute_end_date_time=hit.item.absolute_end,
                audio_source_id=hit.item.audio_source_id,
                audio_start_offset=hit.item.audio_start_offset,
                audio_end_offset=hit.item.audio_end_offset,
                speaker_id=hit.item.speaker_id,
                speaker_label=hit.item.speaker_label,
                score=round(hit.score, 6),
                source=hit.source,
            )
            for hit in hits
        ],
        applied_range=applied,
    )


def _user_zone(request: Request) -> tzinfo:
    name = getattr(request.app.state.settings, "timezone", "UTC") or "UTC"
    try:
        return ZoneInfo(name)
    except Exception:
        # 时区名写错不该让检索整体 500：退回 UTC，只是日期边界不精确
        return UTC


def _parse_time(value: str | None, field: str) -> Any:
    if value is None:
        return None
    from datetime import datetime

    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise AppError(400, "时间格式不合法", f"{field} 需要 ISO 8601 时间") from exc

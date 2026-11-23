"""时间点标签 CRUD。

标签标的是「某个时刻发生了这件事」，所以除了自己的增删改查，还承担一个检索作用：
把标签时间解析成「哪句话」，这样按标签过滤转写就能定位到具体句子。
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

from qarecorder.repositories import Tag, TranscriptItem

from .deps import CurrentUserDep
from .errors import AppError

router = APIRouter(tags=["tag"])


class ApiModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class TagInput(ApiModel):
    name: str = Field(min_length=1, max_length=100)
    absolute_date_time: datetime
    description: str | None = Field(default=None, max_length=500)
    audio_source_id: int | None = Field(default=None, ge=1)
    audio_offset: int | None = Field(default=None, ge=0)


class TagOut(ApiModel):
    id: int
    name: str
    absolute_date_time: datetime
    description: str | None = None
    audio_source_id: int | None = None
    audio_offset: int | None = None


class TagList(ApiModel):
    items: list[TagOut]


def _res(request: Request) -> Any:
    return request.app.state.res


ResDep = Annotated[Any, Depends(_res)]


def resolve_tag_repo(res: Any) -> Any:
    repo = getattr(res, "tags", None)
    if repo is None:
        raise AppError(501, "标签未启用", "未配置标签仓储")
    return repo


def _out(tag: Tag) -> TagOut:
    return TagOut(
        id=tag.id,
        name=tag.name,
        absolute_date_time=tag.absolute_datetime,
        description=tag.description,
        audio_source_id=tag.audio_source_id,
        audio_offset=tag.audio_offset,
    )


async def resolve_tagged_transcripts(
    *, res: Any, user_id: int, tag_id: int
) -> list[TranscriptItem]:
    """把一个标签解析成它标住的那句话。

    先找「区间覆盖标签时间」的转写；落在静音段找不到时，退一步给时间上最近的一条。
    只给一条而不是整段录音：标签的语义是定位，不是「这个音频源的全部内容」。
    """
    repo = resolve_tag_repo(res)
    tag = await repo.get(user_id=user_id, tag_id=tag_id)
    if tag is None:
        raise AppError(404, "标签不存在")

    item = await res.stt_repo.find_covering(
        user_id=user_id, at=tag.absolute_datetime, audio_source_id=tag.audio_source_id
    )
    if item is not None:
        return [item]

    nearest = await res.stt_repo.find_nearest(
        user_id=user_id, at=tag.absolute_datetime, audio_source_id=tag.audio_source_id
    )
    return [nearest] if nearest is not None else []


async def _require_owned_audio(*, res: Any, user_id: int, audio_source_id: int) -> None:
    """标签可以指向某个音频源里的时刻，但不能指向别人的音频源。

    不校验的话，`audioSourceId` 就成了跨租户探测/污染入口：拿到别人 id 就能把标签
    钉在对方的录音上，而 `resolve_tagged_transcripts` 之后还会按这个 id 去查。
    """
    repo = getattr(res, "audio_repo", None)
    if repo is None:
        raise AppError(501, "音频源未启用", "未配置音频源仓储")
    if await repo.get(user_id=user_id, audio_id=audio_source_id) is None:
        raise AppError(400, "音频源不存在", "audioSourceId 不属于当前用户")


@router.get("/v1/tags", response_model=TagList)
async def list_tags(user: CurrentUserDep, res: ResDep) -> TagList:
    repo = resolve_tag_repo(res)
    return TagList(items=[_out(t) for t in await repo.list(user_id=user.user_id)])


@router.post("/v1/tags", status_code=201, response_model=TagOut)
async def create_tag(payload: TagInput, user: CurrentUserDep, res: ResDep) -> TagOut:
    repo = resolve_tag_repo(res)
    if payload.audio_offset is not None and payload.audio_source_id is None:
        raise AppError(400, "参数不完整", "给了 audioOffset 就必须给 audioSourceId")
    if payload.audio_source_id is not None:
        await _require_owned_audio(
            res=res, user_id=user.user_id, audio_source_id=payload.audio_source_id
        )
    tag = await repo.create(
        user_id=user.user_id,
        name=payload.name.strip(),
        absolute_datetime=payload.absolute_date_time,
        description=payload.description,
        audio_source_id=payload.audio_source_id,
        audio_offset=payload.audio_offset,
    )
    return _out(tag)


@router.patch("/v1/tags/{tag_id}", response_model=TagOut)
async def update_tag(
    tag_id: int, payload: TagInput, user: CurrentUserDep, res: ResDep
) -> TagOut:
    repo = resolve_tag_repo(res)
    if payload.audio_source_id is not None:
        await _require_owned_audio(
            res=res, user_id=user.user_id, audio_source_id=payload.audio_source_id
        )
    tag = await repo.update(
        user_id=user.user_id,
        tag_id=tag_id,
        name=payload.name.strip() or None,
        description=payload.description,
        absolute_datetime=payload.absolute_date_time,
        audio_source_id=payload.audio_source_id,
        audio_offset=payload.audio_offset,
    )
    if tag is None:
        raise AppError(404, "标签不存在")
    return _out(tag)


@router.delete("/v1/tags/{tag_id}", status_code=204)
async def delete_tag(tag_id: int, user: CurrentUserDep, res: ResDep) -> None:
    repo = resolve_tag_repo(res)
    if not await repo.delete(user_id=user.user_id, tag_id=tag_id):
        raise AppError(404, "标签不存在")

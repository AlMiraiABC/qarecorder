"""转写与回放。

playback 只给定位信息，不返回音频：客户端拿 audioSourceId + offsetMs 去
/v1/audio-sources/{id}/content 用 Range 请求目标区段，避免为一次点击复制整个文件。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import PurePosixPath
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Header, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

from .deps import CurrentUserDep
from .errors import AppError
from .tags import resolve_tagged_transcripts

router = APIRouter(tags=["transcript"])


class ApiModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class TranscriptOut(ApiModel):
    id: int
    text: str
    absolute_start_date_time: datetime
    absolute_end_date_time: datetime
    audio_source_id: int
    audio_start_offset: int
    audio_end_offset: int
    speaker_id: int | None = None
    speaker_label: str | None = None


class TranscriptPage(ApiModel):
    items: list[TranscriptOut]
    next_cursor: int | None = None


class PlaybackRef(ApiModel):
    audio_source_id: int
    offset_ms: int
    absolute_time: datetime


class TranscriptionJobOut(ApiModel):
    id: int
    audio_source_id: int
    status: Literal["pending", "running", "done", "failed"]
    attempts: int
    last_error: str | None


def _res(request: Request) -> Any:
    return request.app.state.res


ResDep = Annotated[Any, Depends(_res)]


@router.get("/v1/transcription-jobs/{job_id}", response_model=TranscriptionJobOut)
async def get_transcription_job(
    job_id: int, user: CurrentUserDep, res: ResDep
) -> TranscriptionJobOut:
    job = await res.jobs.get_for_user(user_id=user.user_id, job_id=job_id)
    if job is None:
        raise AppError(404, "转写任务不存在")
    return TranscriptionJobOut(
        id=job.id,
        audio_source_id=job.audio_source_id,
        status=job.status,
        attempts=job.attempts,
        last_error=job.last_error,
    )


def _transcript_out(item: Any) -> TranscriptOut:
    return TranscriptOut(
        id=item.id,
        text=item.text,
        absolute_start_date_time=item.absolute_start,
        absolute_end_date_time=item.absolute_end,
        audio_source_id=item.audio_source_id,
        audio_start_offset=item.audio_start_offset,
        audio_end_offset=item.audio_end_offset,
        speaker_id=item.speaker_id,
        speaker_label=item.speaker_label,
    )


@router.get("/v1/transcripts", response_model=TranscriptPage)
async def list_transcripts(
    user: CurrentUserDep,
    res: ResDep,
    from_: Annotated[datetime | None, Query(alias="from")] = None,
    to: Annotated[datetime | None, Query()] = None,
    speaker_id: Annotated[int | None, Query(alias="speakerId")] = None,
    tag_id: Annotated[int | None, Query(alias="tagId")] = None,
    cursor: Annotated[int | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> TranscriptPage:
    if tag_id is not None:
        tagged = await resolve_tagged_transcripts(
            res=res, user_id=user.user_id, tag_id=tag_id
        )
        return TranscriptPage(
            items=[_transcript_out(i) for i in tagged],
            next_cursor=None,
        )

    items, next_cursor = await res.stt_repo.list_transcripts(
        user_id=user.user_id,
        from_=from_,
        to=to,
        speaker_id=speaker_id,
        cursor=cursor,
        limit=limit,
    )
    return TranscriptPage(
        items=[_transcript_out(i) for i in items],
        next_cursor=next_cursor,
    )


@router.get("/v1/transcripts/{stt_id}", response_model=TranscriptOut)
async def get_transcript(
    stt_id: int, user: CurrentUserDep, res: ResDep
) -> TranscriptOut:
    item = await res.stt_repo.get_item(user_id=user.user_id, stt_id=stt_id)
    if item is None:
        raise AppError(404, "转写不存在")
    return _transcript_out(item)


@router.get("/v1/transcripts/{stt_id}/playback", response_model=PlaybackRef)
async def get_playback(
    stt_id: int, user: CurrentUserDep, res: ResDep
) -> PlaybackRef:
    item = await res.stt_repo.get_item(user_id=user.user_id, stt_id=stt_id)
    if item is None:
        raise AppError(404, "转写不存在")

    return PlaybackRef(
        audio_source_id=item.audio_source_id,
        offset_ms=item.audio_start_offset,
        absolute_time=item.absolute_start,
    )


class TranscriptPatch(ApiModel):
    text: str | None = Field(default=None, min_length=1, max_length=2000)
    speaker_id: int | None = Field(default=None, ge=1)


@router.patch("/v1/transcripts/{stt_id}", response_model=TranscriptOut)
async def patch_transcript(
    stt_id: int,
    payload: TranscriptPatch,
    user: CurrentUserDep,
    res: ResDep,
) -> TranscriptOut:
    if payload.text is None and payload.speaker_id is None:
        raise AppError(400, "没有要修改的字段", "text 与 speakerId 至少提供一个")

    # 归属校验放在写入之前：否则可以把自己的转写挂到别人的说话人上，
    # 既污染对方的人员库，也让「删说话人时清空关联转写」跨租户生效
    if payload.speaker_id is not None:
        speakers = getattr(res, "speakers", None)
        if speakers is None:
            raise AppError(501, "说话人未启用", "未配置说话人仓储")
        if await speakers.get(user_id=user.user_id, speaker_id=payload.speaker_id) is None:
            raise AppError(400, "说话人不存在", "speakerId 不属于当前用户")

    updated = await res.stt_repo.update_text(
        user_id=user.user_id,
        stt_id=stt_id,
        text=payload.text,
        speaker_id=payload.speaker_id,
    )
    if not updated:
        raise AppError(404, "转写不存在")

    item = await res.stt_repo.get_item(user_id=user.user_id, stt_id=stt_id)
    if item is None:  # 极窄的竞态窗口：刚更新完就被删
        raise AppError(404, "转写不存在")

    return _transcript_out(item)


RANGE_PREFIX = "bytes="


def _parse_range(raw: str, total: int) -> tuple[int, int] | None:
    """只支持单区间 `bytes=start-end`。返回闭区间 [start, end]，越界返回 None。"""
    if not raw.startswith(RANGE_PREFIX):
        return None
    spec = raw[len(RANGE_PREFIX) :].strip()
    if "," in spec or "-" not in spec:
        return None

    head, _, tail = spec.partition("-")
    try:
        if head == "":
            # bytes=-N 表示最后 N 字节
            length = int(tail)
            if length <= 0:
                return None
            start = max(0, total - length)
            return start, total - 1
        start = int(head)
        end = int(tail) if tail else total - 1
    except ValueError:
        return None

    if start < 0 or start >= total:
        return None
    return start, min(end, total - 1)


_MEDIA_TYPES = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".webm": "audio/webm",
}


def _media_type(metadata: dict[str, Any]) -> str:
    """按上传时记下的文件名给出 MIME，浏览器才肯直接放进 <audio>。"""
    name = metadata.get("fileName")
    if not isinstance(name, str):
        return "application/octet-stream"
    return _MEDIA_TYPES.get(PurePosixPath(name).suffix.lower(), "application/octet-stream")


@router.get("/v1/audio-sources/{audio_id}/content")
async def get_content(
    audio_id: int,
    request: Request,
    user: CurrentUserDep,
    res: ResDep,
    range_header: Annotated[str | None, Header(alias="Range")] = None,
) -> Response:
    source = await res.audio_repo.get(user_id=user.user_id, audio_id=audio_id)
    if source is None:
        raise AppError(404, "音频源不存在")
    if source.status != "ready" or not source.path:
        raise AppError(409, "音频尚未就绪", f"当前状态 {source.status}")

    media_type = _media_type(source.metadata)
    size = source.size_bytes or 0
    if range_header:
        parsed = _parse_range(range_header, size)
        if parsed is None:
            return Response(
                status_code=416,
                headers={"Content-Range": f"bytes */{size}"},
            )
        start, end = parsed
        chunk = await res.store.get_object_range(key=source.path, start=start, end=end)
        if chunk is None:
            raise AppError(404, "音频内容缺失")
        return Response(
            status_code=206,
            content=chunk,
            media_type=media_type,
            headers={
                "Content-Range": f"bytes {start}-{end}/{size}",
                "Accept-Ranges": "bytes",
            },
        )

    data = await res.store.get_object_bytes(key=source.path)
    if data is None:
        raise AppError(404, "音频内容缺失")
    return Response(
        status_code=200,
        content=data,
        media_type=media_type,
        headers={"Accept-Ranges": "bytes"},
    )

"""音频源与分片上传。

上传是「先建元数据、再传分片、最后合并校验」三步，任何一步中断都能重来：
- 分片按序号覆盖，重传无需先判断是否已成功
- complete 只在全部校验通过后把状态推进到 ready
"""

from __future__ import annotations

import asyncio
import io
import json
import re
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

from qarecorder.audio import (
    CACHE_BUCKETS,
    compute_envelope,
    decode_to_pcm,
    duration_ms,
    resample,
)
from qarecorder.storage import audio_object_key, waveform_cache_key

from .deletion import cascade_delete
from .deps import CurrentUserDep
from .errors import AppError

router = APIRouter(prefix="/v1/audio-sources", tags=["audio"])

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ApiModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class SceneAnnotation(ApiModel):
    offset_ms: int = Field(ge=0)
    duration_ms: int | None = Field(default=None, ge=0)
    labels: list[str] = Field(min_length=1, max_length=3)
    score: float | None = Field(default=None, ge=0, le=1)


class AudioSourceCreate(ApiModel):
    absolute_start_date_time: datetime
    absolute_end_date_time: datetime
    scenes: list[SceneAnnotation] | None = Field(default=None, max_length=500)
    metadata: dict[str, Any] | None = None


class AudioSourceCreated(ApiModel):
    id: int
    upload_url: str
    part_size: int


class CompleteRequest(ApiModel):
    total_parts: int = Field(ge=1)
    sha256: str


class PartItem(ApiModel):
    n: int
    size: int
    etag: str


class PartList(ApiModel):
    parts: list[PartItem]


class AudioSourceOut(ApiModel):
    id: int
    absolute_start_date_time: datetime
    absolute_end_date_time: datetime
    status: str
    size_bytes: int | None = None
    sha256: str | None = None
    created_at: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)


class AudioSourcePage(ApiModel):
    items: list[AudioSourceOut]
    next_cursor: int | None = None


class WaveformResponse(ApiModel):
    audio_source_id: int
    duration_ms: int
    buckets: int
    peaks: list[float]
    rms: list[float]


def _res(request: Request) -> Any:
    return request.app.state.res


def _get_repo(request: Request) -> Any:
    return request.app.state.res.audio_repo


def _get_store(request: Request) -> Any:
    return request.app.state.res.store


def _get_jobs(request: Request) -> Any:
    return request.app.state.res.jobs


RepoDep = Annotated[Any, Depends(_get_repo)]
StoreDep = Annotated[Any, Depends(_get_store)]
JobsDep = Annotated[Any, Depends(_get_jobs)]
ResDep = Annotated[Any, Depends(_res)]


def _to_out(row: Any) -> AudioSourceOut:
    return AudioSourceOut(
        id=row.id,
        absolute_start_date_time=row.absolute_start_datetime,
        absolute_end_date_time=row.absolute_end_datetime,
        status=row.status,
        size_bytes=row.size_bytes,
        sha256=row.sha256,
        created_at=row.created_at,
        metadata=row.metadata,
    )


def _audio_object_key(user_id: int, audio_id: int) -> str:
    return audio_object_key(user_id, audio_id)


async def _load_owned(repo: Any, user_id: int, audio_id: int) -> Any:
    row = await repo.get(user_id=user_id, audio_id=audio_id)
    if row is None:
        raise AppError(404, "音频源不存在")
    return row


@router.post("", status_code=201, response_model=AudioSourceCreated)
async def create_audio_source(
    payload: AudioSourceCreate,
    request: Request,
    user: CurrentUserDep,
    repo: RepoDep,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> AudioSourceCreated:
    if payload.absolute_end_date_time <= payload.absolute_start_date_time:
        raise AppError(400, "时间范围不合法", "结束时间必须晚于开始时间")

    settings = request.app.state.settings

    if idempotency_key:
        existing = await repo.find_by_idempotency_key(user_id=user.user_id, key=idempotency_key)
        if existing is not None:
            return AudioSourceCreated(
                id=existing.id,
                upload_url=f"/v1/audio-sources/{existing.id}/parts/{{n}}",
                part_size=settings.upload_part_size,
            )

    metadata = dict(payload.metadata or {})
    if payload.scenes:
        metadata["scenes"] = [s.model_dump(by_alias=True) for s in payload.scenes]

    row = await repo.create(
        user_id=user.user_id,
        absolute_start=payload.absolute_start_date_time,
        absolute_end=payload.absolute_end_date_time,
        metadata=metadata,
        idempotency_key=idempotency_key,
    )
    return AudioSourceCreated(
        id=row.id,
        upload_url=f"/v1/audio-sources/{row.id}/parts/{{n}}",
        part_size=settings.upload_part_size,
    )


@router.get("", response_model=AudioSourcePage)
async def list_audio_sources(
    user: CurrentUserDep,
    repo: RepoDep,
    from_: Annotated[datetime | None, Query(alias="from")] = None,
    to: Annotated[datetime | None, Query()] = None,
    cursor: Annotated[int | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> AudioSourcePage:
    items, next_cursor = await repo.list(
        user_id=user.user_id, from_=from_, to=to, cursor=cursor, limit=limit
    )
    return AudioSourcePage(
        items=[_to_out(row) for row in items],
        next_cursor=next_cursor,
    )


@router.get("/{audio_id}", response_model=AudioSourceOut)
async def get_audio_source(
    audio_id: int, user: CurrentUserDep, repo: RepoDep
) -> AudioSourceOut:
    row = await _load_owned(repo, user.user_id, audio_id)
    return _to_out(row)


@router.delete("/{audio_id}", status_code=204)
async def delete_audio_source(
    audio_id: int, user: CurrentUserDep, res: ResDep
) -> Response:
    await _load_owned(res.audio_repo, user.user_id, audio_id)
    await cascade_delete(res=res, user_id=user.user_id, audio_ids=[audio_id])
    return Response(status_code=204)


@router.get("/{audio_id}/waveform", response_model=WaveformResponse)
async def get_waveform(
    audio_id: int,
    user: CurrentUserDep,
    repo: RepoDep,
    store: StoreDep,
    buckets: Annotated[int, Query(ge=1, le=2000)] = 400,
) -> WaveformResponse:
    row = await _load_owned(repo, user.user_id, audio_id)
    if row.status != "ready" or not row.path:
        raise AppError(409, "音频尚未就绪", f"当前状态 {row.status}")

    cache_key = waveform_cache_key(audio_id)
    cached = await store.get_object_bytes(key=cache_key)
    if cached is not None:
        payload = json.loads(cached)
    else:
        data = await store.get_object_bytes(key=row.path)
        if data is None:
            raise AppError(404, "音频内容缺失")

        pcm = await asyncio.to_thread(decode_to_pcm, io.BytesIO(data))
        peaks, rms = await asyncio.to_thread(compute_envelope, pcm, CACHE_BUCKETS)
        payload = {
            "durationMs": duration_ms(pcm),
            "peaks": peaks,
            "rms": rms,
        }
        # 缓存固定分辨率的包络；不同 buckets 的请求从缓存重采样，不重复解码
        await store.put_object(
            key=cache_key, data=json.dumps(payload, separators=(",", ":")).encode("utf-8")
        )

    return WaveformResponse(
        audio_source_id=audio_id,
        duration_ms=int(payload["durationMs"]),
        buckets=min(buckets, len(payload["peaks"])),
        peaks=resample(list(payload["peaks"]), buckets),
        rms=resample(list(payload["rms"]), buckets),
    )


@router.put("/{audio_id}/parts/{number}", status_code=204)
async def upload_part(
    audio_id: int,
    number: int,
    request: Request,
    user: CurrentUserDep,
    repo: RepoDep,
    store: StoreDep,
) -> Response:
    settings = request.app.state.settings
    row = await _load_owned(repo, user.user_id, audio_id)

    if row.status != "pending":
        raise AppError(409, "状态不允许上传", f"当前状态 {row.status}")
    if number < 1 or number > settings.upload_max_parts:
        raise AppError(400, "分片序号越界", f"允许 1..{settings.upload_max_parts}")

    data = await request.body()
    if not data:
        raise AppError(400, "分片为空")
    if len(data) > settings.upload_part_max_size:
        raise AppError(413, "分片过大", f"上限 {settings.upload_part_max_size} 字节")

    await store.put_part(audio_id=audio_id, number=number, data=data)
    return Response(status_code=204)


@router.get("/{audio_id}/parts", response_model=PartList)
async def list_parts(
    audio_id: int,
    user: CurrentUserDep,
    repo: RepoDep,
    store: StoreDep,
) -> PartList:
    await _load_owned(repo, user.user_id, audio_id)
    parts = await store.list_parts(audio_id=audio_id)
    return PartList(parts=[PartItem(n=p.number, size=p.size, etag=p.etag) for p in parts])


@router.post("/{audio_id}/complete", status_code=202)
async def complete_upload(
    audio_id: int,
    payload: CompleteRequest,
    request: Request,
    user: CurrentUserDep,
    repo: RepoDep,
    store: StoreDep,
    jobs: JobsDep,
) -> dict[str, Any]:
    settings = request.app.state.settings
    row = await _load_owned(repo, user.user_id, audio_id)

    if row.status == "ready":
        raise AppError(409, "已提交过", "该音频源已完成上传")
    if row.status == "failed":
        raise AppError(409, "状态不允许提交", "该音频源已标记失败，请新建")
    if payload.total_parts > settings.upload_max_parts:
        raise AppError(400, "分片数越界", f"上限 {settings.upload_max_parts}")

    expected = payload.sha256.strip().lower()
    if not SHA256_RE.match(expected):
        raise AppError(400, "sha256 格式不正确", "需为 64 位十六进制")

    object_key = _audio_object_key(user.user_id, audio_id)
    try:
        result = await store.assemble(
            audio_id=audio_id, total_parts=payload.total_parts, key=object_key
        )
    except ValueError as exc:
        raise AppError(409, "分片不完整", str(exc)) from exc

    if result.sha256 != expected:
        await store.delete_object(key=object_key)
        raise AppError(409, "内容校验失败", f"实际 sha256 为 {result.sha256}")

    await repo.mark_ready(
        audio_id=audio_id, path=object_key, size_bytes=result.size, sha256=result.sha256
    )
    await store.delete_parts(audio_id=audio_id)

    # 入队即返回，转写由 worker 异步执行
    job = await jobs.enqueue(user_id=user.user_id, audio_source_id=audio_id)

    return {
        "id": audio_id,
        "status": "ready",
        "sizeBytes": result.size,
        "sha256": result.sha256,
        "jobId": job.id,
    }

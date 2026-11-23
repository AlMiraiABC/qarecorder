"""异步任务：导出与下载。

导出走异步：入队即返回 id，客户端轮询 `GET /v1/jobs/{id}`，完成后 `download`。
原因是导出可能跨几小时录音，同步返回会让请求挂住、也无法在断线后重试。
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

from .deps import CurrentUserDep
from .errors import AppError

router = APIRouter(tags=["export"])


class ApiModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class JobCreate(ApiModel):
    job_type: str = Field(pattern="^(export|summarize)$")
    from_date_time: datetime | None = Field(default=None, alias="from")
    to_date_time: datetime | None = Field(default=None, alias="to")
    speaker_id: int | None = None
    tag_id: int | None = None
    include_audio: bool = True


class AsyncJobOut(ApiModel):
    id: str
    job_type: str
    status: str
    progress: int
    size_bytes: int | None = None
    download_url: str | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    expires_at: datetime | None = None


def _res(request: Request) -> Any:
    return request.app.state.res


ResDep = Annotated[Any, Depends(_res)]


def _to_out(job: Any) -> AsyncJobOut:
    return AsyncJobOut(
        id=job.id,
        job_type=job.job_type,
        status=job.status,
        progress=job.progress,
        size_bytes=job.size_bytes,
        download_url=f"/v1/jobs/{job.id}/download" if job.status == "done" else None,
        result=job.result_payload,
        error=job.error,
        expires_at=job.expires_at,
    )


@router.post("/v1/jobs", status_code=202, response_model=AsyncJobOut)
async def create_job(payload: JobCreate, user: CurrentUserDep, res: ResDep) -> AsyncJobOut:
    if getattr(res, "export_jobs", None) is None:
        raise AppError(501, "异步任务未启用", "未配置 async_job 队列")

    if payload.job_type == "summarize":
        raise AppError(501, "总结任务未实现", "需要接入 LLM 与引用校验（M6）")
    if payload.speaker_id is not None:
        raise AppError(501, "暂不支持按说话人导出", "说话人归并（M2）落地后开放")
    if payload.tag_id is not None:
        raise AppError(501, "暂不支持按标签导出", "标签与转写的关联规则待定")
    if (
        payload.from_date_time is not None
        and payload.to_date_time is not None
        and payload.from_date_time >= payload.to_date_time
    ):
        raise AppError(400, "时间区间非法", "from 必须早于 to")

    job = await res.export_jobs.create(
        user_id=user.user_id,
        job_type=payload.job_type,
        payload={
            "from": payload.from_date_time.isoformat() if payload.from_date_time else None,
            "to": payload.to_date_time.isoformat() if payload.to_date_time else None,
            "includeAudio": payload.include_audio,
        },
    )
    return _to_out(job)


@router.get("/v1/jobs/{job_id}", response_model=AsyncJobOut)
async def get_job(job_id: str, user: CurrentUserDep, res: ResDep) -> AsyncJobOut:
    if getattr(res, "export_jobs", None) is None:
        raise AppError(501, "异步任务未启用", "未配置 async_job 队列")
    job = await res.export_jobs.get(user_id=user.user_id, job_id=job_id)
    if job is None:
        raise AppError(404, "任务不存在")
    return _to_out(job)


@router.get("/v1/jobs/{job_id}/download")
async def download_job(job_id: str, user: CurrentUserDep, res: ResDep) -> Response:
    if getattr(res, "export_jobs", None) is None:
        raise AppError(501, "异步任务未启用", "未配置 async_job 队列")

    job = await res.export_jobs.get(user_id=user.user_id, job_id=job_id)
    if job is None:
        raise AppError(404, "任务不存在")
    if job.status == "expired":
        raise AppError(410, "产物已过期", "导出产物保留 7 天，请重新创建导出任务")
    if job.status != "done" or not job.result_path:
        raise AppError(409, "产物尚未就绪", f"当前状态 {job.status}")

    data = await res.store.get_object_bytes(key=job.result_path)
    if data is None:
        raise AppError(409, "产物已过期", "重新创建导出任务")

    return Response(
        content=data,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="qarecorder-export-{job_id[:8]}.zip"'
        },
    )

"""按范围批量删除。

设计约束：**这个入口不开放给智能体**（见 docs/server/agent.md）。模型很容易把
「这些不用留了」理解成整段范围删除，而这个操作不可逆。

三条硬规则：
1. 条件全空时拒绝执行 —— 否则一次漏传参数就是清空账号
2. `dryRun` 默认可用：先看统计再决定，让人有机会发现条件写错了
3. 主库删除与跨库清理分开：主库在一个事务里删干净，对象存储与向量库交给
   purge_task 异步重试，失败可见（见 qarecorder/purge.py）
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

from .deps import CurrentUserDep
from .errors import AppError

router = APIRouter(tags=["deletion"])


class ApiModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class DeletionRequest(ApiModel):
    from_date_time: datetime | None = Field(default=None, alias="from")
    to_date_time: datetime | None = Field(default=None, alias="to")
    speaker_id: int | None = None
    tag_id: int | None = None
    audio_source_ids: list[int] | None = None
    # 默认 true：规格要求「先看统计再决定」是必经步骤，不是可选项（M6）。
    # 真删必须显式写 dryRun=false，接口不会因为漏传就删数据。
    dry_run: bool = True


class DeletionSummary(ApiModel):
    affected_audio_sources: int
    affected_transcripts: int
    purge_task_count: int


def _res(request: Request) -> Any:
    return request.app.state.res


ResDep = Annotated[Any, Depends(_res)]


async def cascade_delete(
    *, res: Any, user_id: int, audio_ids: list[int]
) -> tuple[int, int, int]:
    """级联删除音频源：转写与音频源在主库一起删掉，三库残留交给 purge_task。

    返回 (删除的音频源数, 删除的转写数, 新建的清理任务数)。

    先建清理任务再删主库：反过来的话 stt_id 一删就再也查不到，
    对象存储与向量库的残留就成了无人认领的孤儿。
    """
    if not audio_ids:
        return 0, 0, 0

    stt_ids = await res.stt_repo.list_ids_for_audio(
        user_id=user_id, audio_source_ids=audio_ids
    )

    if res.purge_tasks is None:
        raise AppError(
            501,
            "清理队列未启用",
            "跨库删除需要 purge_task 队列；未配置时无法保证对象存储与向量库无残留",
        )

    purge_count = await res.purge_tasks.enqueue(
        user_id=user_id,
        targets=[("audio_source", i) for i in audio_ids]
        + [("stt_text", i) for i in stt_ids],
    )

    await res.stt_repo.delete_for_audio(user_id=user_id, audio_source_ids=audio_ids)
    await res.audio_repo.delete_many(user_id=user_id, audio_ids=audio_ids)
    return len(audio_ids), len(stt_ids), purge_count


@router.post("/v1/deletions", response_model=DeletionSummary)
async def create_deletion(
    payload: DeletionRequest, user: CurrentUserDep, res: ResDep
) -> DeletionSummary:
    if payload.speaker_id is not None:
        raise AppError(501, "暂不支持按说话人删除", "说话人归并（M2）落地后开放")
    if payload.tag_id is not None:
        raise AppError(501, "暂不支持按标签删除", "标签与转写的关联规则待定")

    has_range = payload.from_date_time is not None or payload.to_date_time is not None
    if not has_range and not payload.audio_source_ids:
        raise AppError(
            400,
            "拒绝执行",
            "至少指定 from / to / audioSourceIds 之一；空条件会删除全部数据",
        )
    if (
        payload.from_date_time is not None
        and payload.to_date_time is not None
        and payload.from_date_time >= payload.to_date_time
    ):
        raise AppError(400, "时间区间非法", "from 必须早于 to")

    targets = await res.audio_repo.select_by_range(
        user_id=user.user_id,
        from_=payload.from_date_time,
        to=payload.to_date_time,
        audio_ids=payload.audio_source_ids,
    )
    audio_ids = [row.id for row in targets]
    stt_ids = await res.stt_repo.list_ids_for_audio(
        user_id=user.user_id, audio_source_ids=audio_ids
    )

    if payload.dry_run or not audio_ids:
        return DeletionSummary(
            affected_audio_sources=len(audio_ids),
            affected_transcripts=len(stt_ids),
            purge_task_count=0,
        )

    deleted_audio, deleted_stt, purge_count = await cascade_delete(
        res=res, user_id=user.user_id, audio_ids=audio_ids
    )

    return DeletionSummary(
        affected_audio_sources=deleted_audio,
        affected_transcripts=deleted_stt,
        purge_task_count=purge_count,
    )

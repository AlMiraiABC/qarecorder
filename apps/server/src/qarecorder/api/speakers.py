"""说话人管理与合并。

M2 声纹还没做，所以没有「自动识别说话人」；但用户管理现在就必须有：
聚类一定会把同一个人拆成两个，合并是唯一补救手段；重命名是占位条目转正的唯一路径。

合并不可撤销（见 repositories/speaker.py 的说明），所以这里强制要求显式传
`sourceSpeakerId`，不做「合并所有同名」这类批量动作。
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

from qarecorder.repositories import Speaker

from .deps import CurrentUserDep
from .errors import AppError

router = APIRouter(tags=["speaker"])


class ApiModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class SpeakerCreate(ApiModel):
    name: str = Field(min_length=1, max_length=100)
    sample_transcript_ids: list[int] | None = None


class SpeakerRename(ApiModel):
    name: str = Field(min_length=1, max_length=100)


class MergeRequest(ApiModel):
    source_speaker_id: int = Field(ge=1)


class SpeakerOut(ApiModel):
    id: int
    name: str
    is_placeholder: bool
    has_voiceprint: bool


class SpeakerList(ApiModel):
    items: list[SpeakerOut]


class MergeResult(ApiModel):
    moved_transcripts: int


def _res(request: Request) -> Any:
    return request.app.state.res


ResDep = Annotated[Any, Depends(_res)]


def _repo(res: Any) -> Any:
    repo = getattr(res, "speakers", None)
    if repo is None:
        raise AppError(501, "说话人管理未启用", "未配置说话人仓储")
    return repo


def _out(speaker: Speaker) -> SpeakerOut:
    return SpeakerOut(
        id=speaker.id,
        name=speaker.name,
        is_placeholder=speaker.is_placeholder,
        has_voiceprint=speaker.voiceprint_ref is not None,
    )


@router.get("/v1/speakers", response_model=SpeakerList)
async def list_speakers(
    user: CurrentUserDep,
    res: ResDep,
    placeholder: Annotated[bool | None, Query()] = None,
) -> SpeakerList:
    repo = _repo(res)
    speakers = await repo.list(user_id=user.user_id, placeholder_only=bool(placeholder))
    return SpeakerList(items=[_out(s) for s in speakers])


@router.post("/v1/speakers", status_code=201, response_model=SpeakerOut)
async def create_speaker(
    payload: SpeakerCreate, user: CurrentUserDep, res: ResDep
) -> SpeakerOut:
    repo = _repo(res)
    # 手动建档的说话人一律视为已命名；声纹要等 M2 提取后才写入
    speaker = await repo.create(
        user_id=user.user_id,
        name=payload.name.strip(),
        voiceprint_ref=None,
        is_placeholder=False,
    )
    for stt_id in payload.sample_transcript_ids or []:
        await repo.add_sample(user_id=user.user_id, speaker_id=speaker.id, stt_text_id=stt_id)
    return _out(speaker)


@router.patch("/v1/speakers/{speaker_id}", response_model=SpeakerOut)
async def rename_speaker(
    speaker_id: int, payload: SpeakerRename, user: CurrentUserDep, res: ResDep
) -> SpeakerOut:
    repo = _repo(res)
    speaker = await repo.rename(
        user_id=user.user_id, speaker_id=speaker_id, name=payload.name.strip()
    )
    if speaker is None:
        raise AppError(404, "说话人不存在")
    return _out(speaker)


@router.delete("/v1/speakers/{speaker_id}", status_code=204)
async def delete_speaker(speaker_id: int, user: CurrentUserDep, res: ResDep) -> None:
    repo = _repo(res)
    if not await repo.delete(user_id=user.user_id, speaker_id=speaker_id):
        raise AppError(404, "说话人不存在")


@router.post("/v1/speakers/{speaker_id}/merge", response_model=MergeResult)
async def merge_speaker(
    speaker_id: int, payload: MergeRequest, user: CurrentUserDep, res: ResDep
) -> MergeResult:
    repo = _repo(res)
    if payload.source_speaker_id == speaker_id:
        raise AppError(400, "参数不合法", "不能把说话人合并到自己")

    try:
        moved = await repo.merge(
            user_id=user.user_id, target_id=speaker_id, source_id=payload.source_speaker_id
        )
    except LookupError as exc:
        raise AppError(404, "说话人不存在") from exc
    except ValueError as exc:
        raise AppError(400, "参数不合法", str(exc)) from exc
    return MergeResult(moved_transcripts=moved)


@router.get("/v1/speakers/{speaker_id}/samples")
async def list_samples(speaker_id: int, user: CurrentUserDep, res: ResDep) -> dict[str, Any]:
    repo = _repo(res)
    speaker = await repo.get(user_id=user.user_id, speaker_id=speaker_id)
    if speaker is None:
        raise AppError(404, "说话人不存在")

    stt_ids = await repo.sample_ids(user_id=user.user_id, speaker_id=speaker_id)
    items = await res.stt_repo.list_by_ids(user_id=user.user_id, stt_ids=stt_ids)
    return {
        "items": [
            {
                "id": i.id,
                "text": i.text,
                "absoluteStartDateTime": i.absolute_start,
                "absoluteEndDateTime": i.absolute_end,
                "audioSourceId": i.audio_source_id,
                "audioStartOffset": i.audio_start_offset,
                "audioEndOffset": i.audio_end_offset,
                "speakerId": i.speaker_id,
                "speakerLabel": i.speaker_label,
            }
            for i in items
        ]
    }


@router.post("/v1/speakers/{speaker_id}/samples", status_code=201)
async def add_sample(
    speaker_id: int, payload: dict[str, Any], user: CurrentUserDep, res: ResDep
) -> dict[str, Any]:
    repo = _repo(res)
    stt_id = payload.get("transcriptId")
    if not isinstance(stt_id, int):
        raise AppError(400, "参数不合法", "需要 transcriptId")

    speaker = await repo.get(user_id=user.user_id, speaker_id=speaker_id)
    if speaker is None:
        raise AppError(404, "说话人不存在")
    item = await res.stt_repo.get_item(user_id=user.user_id, stt_id=stt_id)
    if item is None:
        raise AppError(404, "转写不存在")

    created = await repo.add_sample(
        user_id=user.user_id, speaker_id=speaker_id, stt_text_id=stt_id
    )
    return {"added": created, "transcriptId": stt_id}

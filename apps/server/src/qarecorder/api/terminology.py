"""术语表 CRUD。

术语的两个用途（见 docs/server/knowledgebase.md）：精确召回的关键词来源，
以及将来查询改写时的口语归一。
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

from qarecorder.repositories import DuplicateVocabError

from .deps import CurrentUserDep
from .errors import AppError

router = APIRouter(tags=["terminology"])


class ApiModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class TerminologyInput(ApiModel):
    vocab: str = Field(min_length=1, max_length=64)
    description: str | None = Field(default=None, max_length=500)


class TerminologyOut(ApiModel):
    id: int
    vocab: str
    description: str | None = None


class TerminologyList(ApiModel):
    items: list[TerminologyOut]


def _res(request: Request) -> Any:
    return request.app.state.res


ResDep = Annotated[Any, Depends(_res)]


def _repo(res: Any) -> Any:
    repo = getattr(res, "terminology", None)
    if repo is None:
        raise AppError(501, "术语表未启用", "未配置术语仓储")
    return repo


def _out(term: Any) -> TerminologyOut:
    return TerminologyOut(id=term.id, vocab=term.vocab, description=term.description)


@router.get("/v1/terminology", response_model=TerminologyList)
async def list_terminology(user: CurrentUserDep, res: ResDep) -> TerminologyList:
    repo = _repo(res)
    return TerminologyList(items=[_out(t) for t in await repo.list(user_id=user.user_id)])


@router.post("/v1/terminology", status_code=201, response_model=TerminologyOut)
async def create_terminology(
    payload: TerminologyInput, user: CurrentUserDep, res: ResDep
) -> TerminologyOut:
    repo = _repo(res)
    try:
        term = await repo.create(
            user_id=user.user_id,
            vocab=payload.vocab.strip(),
            description=payload.description,
        )
    except DuplicateVocabError as exc:
        raise AppError(409, "术语已存在", f"「{payload.vocab}」已在术语表中") from exc
    return _out(term)


@router.patch("/v1/terminology/{term_id}", response_model=TerminologyOut)
async def update_terminology(
    term_id: int, payload: TerminologyInput, user: CurrentUserDep, res: ResDep
) -> TerminologyOut:
    repo = _repo(res)
    try:
        term = await repo.update(
            user_id=user.user_id,
            term_id=term_id,
            vocab=payload.vocab.strip() or None,
            description=payload.description,
        )
    except DuplicateVocabError as exc:
        raise AppError(409, "术语已存在", f"「{payload.vocab}」已在术语表中") from exc
    if term is None:
        raise AppError(404, "术语不存在")
    return _out(term)


@router.delete("/v1/terminology/{term_id}", status_code=204)
async def delete_terminology(term_id: int, user: CurrentUserDep, res: ResDep) -> None:
    repo = _repo(res)
    if not await repo.delete(user_id=user.user_id, term_id=term_id):
        raise AppError(404, "术语不存在")

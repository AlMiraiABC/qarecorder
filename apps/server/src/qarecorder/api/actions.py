"""确认与取消提议的写操作。

状态迁移只在 `pending` 上允许，且用条件更新（`WHERE status='pending'`）保证重复点击
或并发请求不会执行两次。「用户点了两次确认」在真实使用里很常见。
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any, cast

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel

from qarecorder.actions import ActionExecutor, ActionFailed

from .deps import CurrentUserDep
from .errors import AppError

router = APIRouter(tags=["chat"])


class ApiModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class ActionResult(ApiModel):
    status: str
    detail: str | None = None


def _res(request: Request) -> Any:
    return request.app.state.res


ResDep = Annotated[Any, Depends(_res)]


def _actions(res: Any) -> Any:
    repo = getattr(res, "actions", None)
    if repo is None:
        raise AppError(501, "待确认动作未启用", "未配置 pending_action 仓储")
    return repo


def _executor(res: Any) -> ActionExecutor:
    executor = getattr(res, "action_executor", None)
    if executor is None:
        raise AppError(501, "动作执行器未配置", "未配置 ActionExecutor")
    return cast(ActionExecutor, executor)


@router.post("/v1/actions/{action_id}/confirm", response_model=ActionResult)
async def confirm_action(
    action_id: str, user: CurrentUserDep, res: ResDep
) -> ActionResult:
    repo = _actions(res)
    action = await repo.get(user_id=user.user_id, action_id=action_id)
    if action is None:
        raise AppError(404, "提议不存在")
    if action.status != "pending":
        raise AppError(409, "提议已处理", f"当前状态 {action.status}")
    if action.expires_at <= datetime.now(UTC):
        # 过期不自动改状态：状态是给人看的结论，得显式写下来
        await repo.resolve(action_id=action_id, status="expired", expected="pending")
        raise AppError(409, "提议已过期", "请重新发起")

    # 先抢占状态：并发的两次确认只有一次能拿到
    if not await repo.resolve(action_id=action_id, status="confirmed", expected="pending"):
        raise AppError(409, "提议已处理", "另一请求已确认该提议")

    try:
        detail = await _executor(res).execute(user_id=user.user_id, action=action)
    except ActionFailed as exc:
        await repo.resolve(action_id=action_id, status="failed", expected="confirmed")
        return ActionResult(status="failed", detail=str(exc))
    except Exception as exc:  # 执行期任何异常都要落到状态里，不能静默
        await repo.resolve(action_id=action_id, status="failed", expected="confirmed")
        return ActionResult(status="failed", detail=f"{type(exc).__name__}: {exc}")

    await repo.resolve(action_id=action_id, status="done", expected="confirmed")
    return ActionResult(status="done", detail=detail)


@router.post("/v1/actions/{action_id}/cancel", status_code=204)
async def cancel_action(action_id: str, user: CurrentUserDep, res: ResDep) -> None:
    repo = _actions(res)
    action = await repo.get(user_id=user.user_id, action_id=action_id)
    if action is None:
        raise AppError(404, "提议不存在")
    if action.status != "pending":
        raise AppError(409, "提议已处理", f"当前状态 {action.status}")
    if not await repo.resolve(action_id=action_id, status="cancelled", expected="pending"):
        raise AppError(409, "提议已处理", "另一请求已处理该提议")

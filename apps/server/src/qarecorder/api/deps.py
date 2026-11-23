"""鉴权依赖。

M0 只校验固定 token，换取「接口默认受保护」这个性质。
M6 接入真实用户体系时替换 require_user 的实现，调用方无需改动。
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from .errors import AppError


class CurrentUser:
    """M0 阶段的占位用户。"""

    def __init__(self, user_id: int, display_name: str) -> None:
        self.user_id = user_id
        self.display_name = display_name


def require_user(request: Request) -> CurrentUser:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise AppError(401, "未认证", "缺少 Bearer token")

    settings = request.app.state.settings
    if token != settings.api_token:
        raise AppError(401, "未认证", "token 无效")

    return CurrentUser(user_id=1, display_name="default")


CurrentUserDep = Annotated[CurrentUser, Depends(require_user)]

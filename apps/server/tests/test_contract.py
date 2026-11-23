"""契约与实现的一致性。

`openapi.yaml` 是客户端的唯一真源：里面写了的路径，实现就必须有。
反方向的偏差（实现了但没写进契约）也检查，只是放宽为告警——内部端点
（比如 /docs）不该出现在契约里。

M0 的 H1 事故正是这里漏了：契约声明 3 个端点，实现一个都没有，
而当时的 CI 只 diff 了生成物，生成物当然和契约一致。
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml
from fastapi import FastAPI

from qarecorder.config import Settings
from qarecorder.main import create_app

SPEC = Path(__file__).resolve().parents[3] / "api" / "openapi.yaml"
HTTP_METHODS = {"get", "put", "post", "delete", "patch", "head", "options", "trace"}
# 契约不描述的内部端点
INTERNAL_PREFIXES = ("/docs", "/redoc", "/openapi.json")


def _normalize(path: str) -> str:
    """`/v1/x/{audio_id}` 与 `/v1/x/{id}` 是同一个路径，参数名不重要。"""
    return re.sub(r"\{[^}]*\}", "{}", path)


def _contract_operations() -> set[tuple[str, str]]:
    doc = yaml.safe_load(SPEC.read_text(encoding="utf-8"))
    out: set[tuple[str, str]] = set()
    for path, item in (doc.get("paths") or {}).items():
        for method in item:
            if method.lower() in HTTP_METHODS:
                out.add((method.upper(), _normalize(path)))
    return out


def _implemented_operations(app: FastAPI) -> set[tuple[str, str]]:
    """用 FastAPI 自己生成的 spec 取实现侧路由。

    直接遍历 `app.routes` 不可靠：这个版本会把 `include_router` 的路由包成
    懒加载的 `_IncludedRouter`，看不到里面有什么。`app.openapi()` 由路由装饰器
    生成，与手写的 openapi.yaml 完全独立，正是要对照的另一方。
    """
    out: set[tuple[str, str]] = set()
    for path, item in app.openapi().get("paths", {}).items():
        for method in item:
            if method.lower() in HTTP_METHODS:
                out.add((method.upper(), _normalize(path)))
    return out


@pytest.fixture(scope="module")
def operations() -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    app = create_app(Settings(worker_enabled=False))
    return _contract_operations(), _implemented_operations(app)


def test_contract_spec_exists() -> None:
    assert SPEC.is_file(), f"未找到契约文件 {SPEC}"


def test_every_contract_operation_is_implemented(
    operations: tuple[set[tuple[str, str]], set[tuple[str, str]]],
) -> None:
    contract, implemented = operations
    missing = sorted(contract - implemented)

    assert not missing, (
        "契约声明了但没有实现的路由（客户端按契约调用必然 404）：\n"
        + "\n".join(f"  {m} {p}" for m, p in missing)
    )


def test_implemented_operations_are_documented(
    operations: tuple[set[tuple[str, str]], set[tuple[str, str]]],
) -> None:
    contract, implemented = operations
    undocumented = sorted(
        (m, p) for m, p in implemented - contract if not p.startswith(INTERNAL_PREFIXES)
    )

    assert not undocumented, (
        "实现了但没写进契约的路由（客户端无法依赖）：\n"
        + "\n".join(f"  {m} {p}" for m, p in undocumented)
    )

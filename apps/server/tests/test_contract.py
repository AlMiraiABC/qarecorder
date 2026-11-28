"""生成的 OpenAPI 必须与 FastAPI 路由和模型完整同步。"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import yaml

from export_openapi import export_openapi
from qarecorder.config import Settings
from qarecorder.main import create_app

SPEC = Path(__file__).resolve().parents[3] / "api" / "openapi.yaml"


def test_exported_schema_matches_api() -> None:
    app = create_app(Settings(worker_enabled=False))
    assert yaml.safe_load(SPEC.read_text(encoding="utf-8")) == app.openapi(), (
        "API 已修改，请在 apps/server 执行 uv run python export_openapi.py"
    )


def test_export_is_offline_deterministic_and_creates_parent(tmp_path: Path) -> None:
    output = tmp_path / "nested" / "openapi.yaml"
    with patch("qarecorder.main.asyncpg.create_pool", side_effect=AssertionError("不应连接数据库")):
        export_openapi(output)
        first = output.read_bytes()
        export_openapi(output)
    assert output.read_bytes() == first
    assert b"\r\n" not in first
    assert yaml.safe_load(first)["paths"]

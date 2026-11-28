"""从 FastAPI 路由和模型导出 OpenAPI，不启动应用生命周期。"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from qarecorder.config import Settings
from qarecorder.main import create_app

DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "api" / "openapi.yaml"


def export_openapi(output: Path) -> None:
    app = create_app(Settings(worker_enabled=False))
    content = "# 自动生成：在 apps/server 执行 uv run python export_openapi.py，请勿手工编辑。\n"
    content += yaml.safe_dump(app.openapi(), allow_unicode=True, sort_keys=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(content)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT.resolve())
    args = parser.parse_args()
    export_openapi(args.output)
    print(f"OpenAPI 已导出：{args.output}")


if __name__ == "__main__":
    main()

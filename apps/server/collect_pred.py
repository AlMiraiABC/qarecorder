"""把服务端的转写导出成 evaluate.py 能吃的 prediction JSON。

真实录音一上传就能跑分，不用先手工抄一遍结果：

    # 1. 起服务、上传录音（走 tools/dev-console.html 或 API）
    # 2. 导出预测
    python collect_pred.py --out pred/ --map 1=meeting.wav
    # 3. 用标注比对
    cd ../../experiments/asr-spike
    python evaluate.py --golden golden.jsonl --pred ../../apps/server/pred/1.json

`--map` 是必要的：服务端只知道 audioSourceId，而标注里写的是原始文件名，
两者没有必然联系。与其猜，不如显式给映射；没给的用 `{id}.wav` 兜底。
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

DEFAULT_BASE = "http://127.0.0.1:8000"


def _get(base: str, token: str, path: str) -> dict[str, Any]:
    request = urllib.request.Request(
        f"{base}{path}",
        headers={"Authorization": f"Bearer {token}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return dict(json.loads(response.read().decode("utf-8")))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:200]
        raise SystemExit(f"请求失败 {path}：HTTP {exc.code} {detail}") from exc
    except urllib.error.URLError as exc:
        raise SystemExit(f"连不上 {base}：{exc.reason}（服务起了吗？）") from exc


def fetch_transcripts(base: str, token: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    cursor: int | None = None
    for _ in range(500):
        query = f"/v1/transcripts?limit=200{f'&cursor={cursor}' if cursor else ''}"
        page = _get(base, token, query)
        items.extend(page.get("items", []))
        cursor = page.get("nextCursor")
        if not cursor:
            return items
    raise SystemExit("转写条数超过 10 万，疑似分页没有推进")


def build_predictions(
    items: list[dict[str, Any]], mapping: dict[int, str]
) -> dict[int, dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        grouped[item["audioSourceId"]].append(item)

    predictions: dict[int, dict[str, Any]] = {}
    for audio_id, rows in grouped.items():
        rows.sort(key=lambda r: (r["audioStartOffset"], r["id"]))
        predictions[audio_id] = {
            "audio": mapping.get(audio_id, f"{audio_id}.wav"),
            "backend": "qarecorder-server",
            "model": "asr",
            "segments": [
                {
                    "id": row["id"],
                    "startMs": row["audioStartOffset"],
                    "endMs": row["audioEndOffset"],
                    "text": row["text"],
                    "speakerLabel": row.get("speakerLabel"),
                }
                for row in rows
            ],
        }
    return predictions


def parse_mapping(values: list[str]) -> dict[int, str]:
    mapping: dict[int, str] = {}
    for value in values:
        if "=" not in value:
            raise SystemExit(f"--map 需要 id=文件名 的形式：{value}")
        raw_id, name = value.split("=", 1)
        try:
            mapping[int(raw_id)] = name
        except ValueError as exc:
            raise SystemExit(f"--map 的 id 必须是数字：{value}") from exc
    return mapping


def main() -> int:
    parser = argparse.ArgumentParser(description="从 QARecorder 服务导出 prediction JSON")
    parser.add_argument("--base-url", default=DEFAULT_BASE)
    parser.add_argument("--token", default="dev-token")
    parser.add_argument("--out", type=Path, required=True, help="输出目录")
    parser.add_argument(
        "--map",
        action="append",
        default=[],
        metavar="ID=FILE",
        help="audioSourceId 到标注文件名的映射，可重复",
    )
    args = parser.parse_args()

    items = fetch_transcripts(args.base_url, args.token)
    if not items:
        print("服务端没有转写。先上传音频并等待转写完成。", file=sys.stderr)
        return 1

    predictions = build_predictions(items, parse_mapping(args.map))
    args.out.mkdir(parents=True, exist_ok=True)

    for audio_id, payload in sorted(predictions.items()):
        target = args.out / f"{audio_id}.json"
        # newline="\n"：Windows 默认写 CRLF，会让产物在 git 里看着像整文件改动
        with target.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        print(
            f"{target}  audio={payload['audio']}  segments={len(payload['segments'])}"
        )

    unmapped = sorted(a for a in predictions if a not in parse_mapping(args.map))
    if unmapped:
        print(
            f"\n提示：{unmapped} 用的是默认文件名 {{id}}.wav，"
            "与标注对不上时用 --map 指定",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

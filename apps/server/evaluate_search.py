"""对运行中的 QARecorder 执行 M3 检索评测。

用法：
  uv run python evaluate_search.py --base-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_DATA = Path(__file__).resolve().parent / "eval" / "qa.jsonl"


def load_cases(path: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_number}: JSON 非法：{exc}") from exc
            if not isinstance(case.get("question"), str) or not isinstance(
                case.get("expectedText"), str
            ):
                raise SystemExit(f"{path}:{line_number}: 缺少 question 或 expectedText")
            cases.append(case)
    return cases


def search(base_url: str, token: str, question: str, top_k: int) -> dict[str, Any]:
    body = json.dumps({"query": question, "topK": top_k}).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/search",
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return dict(json.loads(response.read().decode("utf-8")))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise SystemExit(f"检索失败 HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise SystemExit(f"连不上 {base_url}：{exc.reason}") from exc


def evaluate(
    cases: list[dict[str, Any]], base_url: str, token: str, top_k: int
) -> dict[str, Any]:
    recalls: list[bool] = []
    uncited: list[str] = []
    empty_answers: list[str] = []
    misses: list[str] = []

    for case in cases:
        question = str(case["question"])
        expected = str(case["expectedText"])
        must_not = case.get("mustNotContain", [])
        response = search(base_url, token, question, top_k)
        items = response.get("items", [])

        hit = any(expected in str(item.get("text", "")) for item in items)
        recalls.append(hit)
        if not hit:
            misses.append(question)

        for item in items:
            if any(phrase in str(item.get("text", "")) for phrase in must_not):
                empty_answers.append(question)
            has_citation = (
                isinstance(item.get("audioSourceId"), int)
                and isinstance(item.get("audioStartOffset"), int)
                and isinstance(item.get("audioEndOffset"), int)
                and int(item["audioEndOffset"]) >= int(item["audioStartOffset"])
            )
            if not has_citation:
                uncited.append(question)

    recall = sum(recalls) / len(recalls) if recalls else 0.0
    return {
        "cases": len(cases),
        "topK": top_k,
        "recallHitRate": recall,
        "misses": misses,
        "emptyAnswerQuestions": empty_answers,
        "uncitedHitCount": len(uncited),
        "pass": len(cases) >= 50
        and recall >= 0.90
        and not empty_answers
        and not uncited,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="运行 M3 检索问答评测")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--token", default="dev-token")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()

    cases = load_cases(args.data)
    result = evaluate(cases, args.base_url, args.token, args.top_k)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if bool(result["pass"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())

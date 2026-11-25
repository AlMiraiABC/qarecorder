#!/usr/bin/env python3
"""评测 ASR spike 的输出：CER、边界误差、覆盖完整性、误检率。

只用标准库，无需任何依赖即可运行。

匹配策略：优先按原句 id，否则按时间重叠最大的一对一贪心匹配。
拆句标注按 sourceId 合并后比较整句文本及外部起点，不评估内部切换边界。
漏检 = 标注有、预测没有；误检 = 预测有、标注没有。
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (ValueError, OSError):
            pass

# 评测时忽略的字符：标点、空白、符号
IGNORABLE_CATEGORIES = {"P", "Z", "S"}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    kept = []
    for ch in text:
        if ch.isspace() or unicodedata.category(ch)[0] in IGNORABLE_CATEGORIES:
            continue
        kept.append(ch.lower())
    return "".join(kept)


def edit_distance(a: str, b: str) -> int:
    """Levenshtein 距离，滚动数组。"""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def evaluate_transcript_text(reference: str, hypothesis: str) -> dict[str, int | float]:
    """Compare complete transcript text without requiring sentence timestamps."""
    normalized_reference = normalize(reference)
    normalized_hypothesis = normalize(hypothesis)
    if not normalized_reference:
        raise ValueError("参考文本归一化后为空")
    errors = edit_distance(normalized_reference, normalized_hypothesis)
    return {
        "referenceChars": len(normalized_reference),
        "hypothesisChars": len(normalized_hypothesis),
        "editErrors": errors,
        "cer": errors / len(normalized_reference),
    }


def transcript_from_segments(
    segments: list[dict], text_range_ms: tuple[int, int] | None = None
) -> str:
    """Join prediction segments in time order, optionally selecting a time window."""
    selected = []
    window = (
        {"startMs": text_range_ms[0], "endMs": text_range_ms[1]}
        if text_range_ms is not None
        else None
    )
    for segment in segments:
        start = segment.get("startMs")
        end = segment.get("endMs")
        text = segment.get("text")
        if (
            type(start) is not int or type(end) is not int
            or start < 0 or end < start or not isinstance(text, str)
        ):
            raise ValueError("预测片段缺少有效的 startMs、endMs 或 text")
        if window is None:
            in_window = True
        elif start == end:
            in_window = window["startMs"] <= start < window["endMs"]
        else:
            in_window = overlap_ms(window, segment) > 0
        if in_window:
            selected.append((start, end, text))

    if not selected:
        raise ValueError("所选时间范围内没有预测片段")
    selected.sort(key=lambda item: (item[0], item[1]))
    return "".join(item[2] for item in selected)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def overlap_ms(a: dict, b: dict) -> int:
    return max(0, min(a["endMs"], b["endMs"]) - max(a["startMs"], b["startMs"]))


def crop_pred(gold: list[dict], pred: list[dict], margin_ms: int = 1000) -> list[dict]:
    """把预测裁到标注覆盖的时间窗，供抽样评测使用。

    只标了一小段时，窗口外的预测段会被当成误检，指标失真。
    """
    if not gold:
        return pred
    lo = min(g["startMs"] for g in gold) - margin_ms
    hi = max(g["endMs"] for g in gold) + margin_ms
    return [
        p for p in pred if overlap_ms({"startMs": lo, "endMs": hi}, p) > 0
    ]


def match_segments(
    gold: list[dict], pred: list[dict]
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """返回 (匹配对, 未匹配的 gold 下标, 未匹配的 pred 下标)。

    两边都带转写 id 时按 id 配对：稀疏抽样也能精确对上，边界漂移几秒也不会配错句。
    id 对不上（比如重新转写过，id 全变了）就退回按时间重叠贪心匹配。
    """
    if _ids_usable(gold, pred):
        return _match_by_id(gold, pred)
    return _match_by_overlap(gold, pred)


MIN_ID_HIT_RATE = 0.5


def _ids_usable(gold: list[dict], pred: list[dict]) -> bool:
    if not gold or not pred:
        return False
    if any(g.get("id") is None for g in gold):
        return False
    pred_ids = {p.get("id") for p in pred if p.get("id") is not None}
    hits = sum(1 for g in gold if g["id"] in pred_ids)
    return hits / len(gold) >= MIN_ID_HIT_RATE


def _match_by_id(
    gold: list[dict], pred: list[dict]
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    index_of: dict[int, int] = {}
    for pi, p in enumerate(pred):
        pid = p.get("id")
        if pid is not None:
            index_of.setdefault(pid, pi)

    pairs: list[tuple[int, int]] = []
    missed: list[int] = []
    used: set[int] = set()
    for gi, g in enumerate(gold):
        pi = index_of.get(g["id"])
        if pi is None or pi in used:
            missed.append(gi)
            continue
        pairs.append((gi, pi))
        used.add(pi)

    spurious = [i for i in range(len(pred)) if i not in used]
    return pairs, missed, spurious


def _match_by_overlap(
    gold: list[dict], pred: list[dict]
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    candidates = []
    for gi, g in enumerate(gold):
        for pi, p in enumerate(pred):
            ov = overlap_ms(g, p)
            if ov > 0:
                candidates.append((ov, gi, pi))
    candidates.sort(reverse=True)

    used_g: set[int] = set()
    used_p: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for _, gi, pi in candidates:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        pairs.append((gi, pi))
    pairs.sort()

    missed_gold = [i for i in range(len(gold)) if i not in used_g]
    spurious = [i for i in range(len(pred)) if i not in used_p]
    return pairs, missed_gold, spurious


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    idx = int(round(q * (len(ordered) - 1)))
    return ordered[idx]


def group_split_gold(gold: list[dict]) -> tuple[list[dict], int]:
    """将同一原句的拆分标注按时间合并，不修改输入。"""
    groups: dict[int, list[dict]] = {}
    unsplit_ids = {row.get("id") for row in gold if "sourceId" not in row}
    for row in gold:
        if "sourceId" not in row:
            continue
        source_id = row["sourceId"]
        if type(source_id) is not int:
            raise ValueError("拆句 sourceId 必须是原转写的整数 id")
        if source_id in unsplit_ids:
            raise ValueError(f"拆句 sourceId={source_id} 与未分组标注冲突")
        groups.setdefault(source_id, []).append(row)

    merged: dict[int, dict] = {}
    for source_id, rows in groups.items():
        ids = [row.get("id") for row in rows]
        if (
            len(rows) < 2
            or any(not isinstance(value, (int, str)) or isinstance(value, bool) for value in ids)
            or len(set(ids)) != len(ids)
            or ids.count(source_id) != 1
        ):
            raise ValueError(f"拆句 sourceId={source_id} 缺少片段或片段 id 无效")
        for row in rows:
            start = row.get("startMs")
            end = row.get("endMs")
            if (
                type(start) is not int or type(end) is not int
                or start < 0 or end <= start
                or not isinstance(row.get("text"), str) or not row["text"].strip()
                or not isinstance(row.get("speakerLabel"), str) or not row["speakerLabel"].strip()
            ):
                raise ValueError(f"拆句 sourceId={source_id} 的文字、说话人或时间无效")
        ordered = sorted(rows, key=lambda row: (row["startMs"], row["endMs"]))
        merged[source_id] = {
            "id": source_id,
            "startMs": min(row["startMs"] for row in rows),
            "endMs": max(row["endMs"] for row in rows),
            "text": "".join(row["text"] for row in ordered),
        }

    result: list[dict] = []
    emitted: set[int] = set()
    for row in gold:
        if "sourceId" not in row:
            result.append(row)
        elif row["sourceId"] not in emitted:
            result.append(merged[row["sourceId"]])
            emitted.add(row["sourceId"])
    return result, len(groups)


def evaluate(gold: list[dict], pred: list[dict]) -> dict:
    gold_segments = len(gold)
    gold, split_groups = group_split_gold(gold)
    by_id = _ids_usable(gold, pred)
    pairs, missed_gold, spurious = (
        _match_by_id(gold, pred) if by_id else _match_by_overlap(gold, pred)
    )

    ref_chars = 0
    err_chars = 0
    boundary_errors: list[float] = []
    paired_gold_chars = 0

    for gi, pi in pairs:
        ref = normalize(gold[gi]["text"])
        hyp = normalize(pred[pi].get("text") or "")
        ref_chars += len(ref)
        paired_gold_chars += len(ref)
        err_chars += edit_distance(ref, hyp)
        boundary_errors.append(abs(gold[gi]["startMs"] - pred[pi]["startMs"]))

    # 漏检的句子计入错误（整句算全错），否则漏检多反而 CER 好看
    for gi in missed_gold:
        ref = normalize(gold[gi]["text"])
        ref_chars += len(ref)
        err_chars += len(ref)

    total_gold_chars = sum(len(normalize(g["text"])) for g in gold)
    coverage = paired_gold_chars / total_gold_chars if total_gold_chars else 0.0

    return {
        "goldSegments": gold_segments,
        "goldGroups": len(gold),
        "splitGroups": split_groups,
        "predSegments": len(pred),
        "matchStrategy": "id" if by_id else "time",
        "matched": len(pairs),
        "missed": len(missed_gold),
        "spurious": len(spurious),
        "cer": (err_chars / ref_chars) if ref_chars else float("nan"),
        "boundaryP50Ms": percentile(boundary_errors, 0.5),
        "boundaryP90Ms": percentile(boundary_errors, 0.9),
        "boundaryMaxMs": max(boundary_errors) if boundary_errors else float("nan"),
        "coverage": coverage,
        "spuriousRate": (len(spurious) / len(pred)) if pred else 0.0,
    }


def verdict(metrics: dict, targets: dict) -> dict:
    checks = {
        "CER": metrics["cer"] <= targets["cer"],
        "边界误差P90": metrics["boundaryP90Ms"] <= targets["boundaryP90Ms"],
        "覆盖完整性": metrics["coverage"] >= targets["coverage"],
    }
    return checks


def fmt_pct(x: float) -> str:
    return "n/a" if x != x else f"{x * 100:.1f}%"


def fmt_ms(x: float) -> str:
    return "n/a" if x != x else f"{x:.0f}ms"


def main() -> int:
    p = argparse.ArgumentParser(description="evaluate ASR spike output")
    p.add_argument("--golden", type=Path, help="带时间标注 JSONL")
    p.add_argument("--reference-text", type=Path, help="盲听得到的纯文本参考转写")
    p.add_argument("--pred", type=Path, nargs="+", required=True, help="一个或多个预测 JSON")
    p.add_argument("--target-cer", type=float, default=0.15)
    p.add_argument("--target-boundary-p90-ms", type=float, default=200.0)
    p.add_argument("--target-coverage", type=float, default=0.95)
    p.add_argument(
        "--text-range-ms",
        nargs=2,
        type=int,
        metavar=("START_MS", "END_MS"),
        help="纯文本评测对应的音频范围；参考文本应覆盖该范围内完整句子",
    )
    p.add_argument(
        "--crop-pred",
        action="store_true",
        help="把预测裁到标注时间窗内；抽样标注时用，否则窗口外预测全算误检",
    )
    p.add_argument("--json-out", type=Path, help="把结果写成 JSON")
    args = p.parse_args()

    if (args.golden is None) == (args.reference_text is None):
        p.error("必须且只能指定 --golden 或 --reference-text 其中一个")
    if args.reference_text and args.crop_pred:
        p.error("--crop-pred 只适用于带时间标注的 --golden")
    if args.text_range_ms:
        start_ms, end_ms = args.text_range_ms
        if args.reference_text is None:
            p.error("--text-range-ms 只适用于 --reference-text")
        if start_ms < 0 or end_ms <= start_ms:
            p.error("--text-range-ms 必须是有效的起止毫秒范围")

    if args.reference_text:
        try:
            reference_text = args.reference_text.read_text(encoding="utf-8-sig")
            if not normalize(reference_text):
                raise ValueError("参考文本归一化后为空")
        except (OSError, ValueError) as exc:
            print(f"无法读取参考文本：{exc}", file=sys.stderr)
            return 1
        all_gold = None
    else:
        all_gold = load_jsonl(args.golden)
        reference_text = None

    targets = {
        "cer": args.target_cer,
        "boundaryP90Ms": args.target_boundary_p90_ms,
        "coverage": args.target_coverage,
    }

    results = []
    for pred_path in args.pred:
        payload = json.loads(pred_path.read_text(encoding="utf-8"))
        pred = payload.get("segments", [])
        if reference_text is not None:
            try:
                hypothesis = transcript_from_segments(
                    pred,
                    tuple(args.text_range_ms) if args.text_range_ms else None,
                )
                metrics = evaluate_transcript_text(reference_text, hypothesis)
            except ValueError as exc:
                print(f"无法评测 {pred_path.name}：{exc}", file=sys.stderr)
                return 1
            checks = {"CER": metrics["cer"] <= targets["cer"]}
            results.append(
                {
                    "prediction": pred_path.name,
                    "model": payload.get("model"),
                    "backend": payload.get("backend"),
                    "scope": "transcript-only",
                    **metrics,
                    "checks": checks,
                    "passed": all(checks.values()),
                }
            )
            continue

        audio = payload.get("audio")
        audio_key = Path(audio).name if audio else None
        gold = [g for g in all_gold if Path(g["audio"]).name == audio_key] if audio_key else all_gold
        if not gold:
            print(f"跳过 {pred_path.name}：标注中没有 audio={audio}", file=sys.stderr)
            continue

        if args.crop_pred:
            pred = crop_pred(gold, pred)

        try:
            metrics = evaluate(gold, pred)
        except ValueError as exc:
            print(f"标注无效：{exc}", file=sys.stderr)
            return 1
        checks = verdict(metrics, targets)
        results.append(
            {
                "prediction": pred_path.name,
                "model": payload.get("model"),
                "backend": payload.get("backend"),
                **metrics,
                "checks": checks,
                "passed": all(checks.values()),
            }
        )

    if not results:
        print("没有任何结果可比对", file=sys.stderr)
        return 1

    if reference_text is not None:
        header = (
            f"{'model':<34}{'CER':>9}{'ref chars':>11}{'hyp chars':>11}"
            f"{'errors':>9}{'result':>8}"
        )
    else:
        header = (
            f"{'model':<34}{'CER':>9}{'P90':>10}{'coverage':>10}{'missed':>8}{'spurious':>9}{'result':>8}"
        )
    print(header)
    print("-" * len(header))
    for r in results:
        model = str(r["model"] or r["prediction"])
        if r.get("scope") == "transcript-only":
            print(
                f"{model[:32]:<34}"
                f"{fmt_pct(r['cer']):>9}"
                f"{r['referenceChars']:>11}"
                f"{r['hypothesisChars']:>11}"
                f"{r['editErrors']:>9}"
                f"{'PASS' if r['passed'] else 'FAIL':>8}"
            )
        else:
            print(
                f"{model[:32]:<34}"
                f"{fmt_pct(r['cer']):>9}"
                f"{fmt_ms(r['boundaryP90Ms']):>10}"
                f"{fmt_pct(r['coverage']):>10}"
                f"{r['missed']:>8}"
                f"{r['spurious']:>9}"
                f"{'PASS' if r['passed'] else 'FAIL':>8}"
            )

    print()
    if reference_text is not None:
        print(f"目标：CER <= {fmt_pct(targets['cer'])}；纯文本模式不评估边界误差与覆盖率")
    else:
        print(
            f"目标：CER <= {fmt_pct(targets['cer'])}，"
            f"边界误差 P90 <= {fmt_ms(targets['boundaryP90Ms'])}，"
            f"覆盖 >= {fmt_pct(targets['coverage'])}"
        )

    for r in results:
        if r.get("splitGroups", 0):
            print(
                f"  注：{r['prediction']} 的 {r['splitGroups']} 条原句含拆句标注；"
                "文字按时间拼接，边界仅比较原句外部起点，不评估说话人切换点"
            )
        if r.get("matchStrategy") == "id" and r["spurious"]:
            print(
                f"  注：{r['prediction']} 按转写 id 配对，"
                f"「误检」列的 {r['spurious']} 段其实是你没标注到的句子，不是识别错误"
            )

    for r in results:
        failed = [k for k, ok in r["checks"].items() if not ok]
        if failed:
            print(f"  {r['prediction']}: 未达标 — {', '.join(failed)}")

    if args.json_out:
        with args.json_out.open("w", encoding="utf-8", newline="\n") as f:
            json.dump({"targets": targets, "results": results}, f, ensure_ascii=False, indent=2)
            f.write("\n")
        print(f"结果写到 {args.json_out}")

    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

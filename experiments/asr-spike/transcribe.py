#!/usr/bin/env python3
"""ASR Spike：音频 → 人声段 → 带时间戳的文本。

刻意写成一个一次性脚本而非产品代码：只负责产出可评测的数据，不追求工程性。
两种后端：
  mock           读 golden.jsonl 造出带误差的预测，零依赖，用于验证评测链路
  openai         OpenAI 兼容接口（如 vLLM 部署的 Qwen3-ASR），需自备服务

用法见 README.md。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

# Windows 控制台默认 GBK，强制 UTF-8 输出避免中文乱码
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (ValueError, OSError):
            pass


def load_golden(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_prediction(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # newline="\n" 防止 Windows 下写出 CRLF，与仓库换行约定冲突
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


# ---------------------------------------------------------------- mock

def run_mock(args) -> dict:
    """按 golden 造预测，人为注入时间抖动、字符替换与漏检，用于验证 evaluate.py。"""
    rng = random.Random(args.seed)
    gold = [r for r in load_golden(args.golden) if r.get("audio") == args.mock_audio]

    segments = []
    for row in gold:
        if rng.random() < args.mock_drop_rate:
            continue

        start = int(row["startMs"] + rng.gauss(0, args.mock_jitter_ms))
        end = int(row["endMs"] + rng.gauss(0, args.mock_jitter_ms))
        start = max(0, start)
        end = max(start + 200, end)

        segments.append(
            {
                "startMs": start,
                "endMs": end,
                "text": corrupt_text(row["text"], args.mock_cer, rng),
                "speakerLabel": row.get("speakerLabel", "spk0"),
            }
        )

    # 少量误检：凭空插入几段
    for _ in range(args.mock_false_positives):
        if not segments:
            break
        base = rng.choice(segments)
        segments.append(
            {
                "startMs": base["startMs"] + rng.randint(-500, 500),
                "endMs": base["endMs"],
                "text": "",
                "speakerLabel": base.get("speakerLabel", "spk0"),
                "spurious": True,
            }
        )

    segments.sort(key=lambda s: s["startMs"])
    return {
        "audio": args.mock_audio,
        "backend": "mock",
        "model": f"mock(seed={args.seed},cer={args.mock_cer},jitter={args.mock_jitter_ms}ms)",
        "segments": segments,
    }


def corrupt_text(text: str, cer: float, rng: random.Random) -> str:
    """按目标 CER 随机替换/删除字符。"""
    if cer <= 0 or not text:
        return text
    chars = list(text)
    n_ops = max(1, int(round(len(chars) * cer)))
    for _ in range(n_ops):
        if not chars:
            break
        idx = rng.randrange(len(chars))
        op = rng.random()
        if op < 0.6:
            chars[idx] = rng.choice("的了是在我有个人这那")
        elif op < 0.85:
            chars.pop(idx)
        else:
            chars.insert(idx, rng.choice("吗呢吧啊"))
    return "".join(chars)


# --------------------------------------------------------------- openai

def run_openai(args) -> dict:
    """按固定窗口切块上传，返回带时间戳的段落。适合自建的 OpenAI 兼容 ASR 服务。"""
    try:
        import soundfile as sf
        import requests
    except ImportError:
        sys.exit("缺少依赖：pip install soundfile requests numpy\n或改用 --backend mock。")

    import io

    audio, sr = sf.read(str(args.audio), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    chunk = int(args.chunk_seconds * sr)
    total = len(audio)
    segments: list[dict] = []

    headers = {}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"

    for offset in range(0, total, chunk):
        piece = audio[offset : offset + chunk]
        buf = io.BytesIO()
        sf.write(buf, piece, sr, format="WAV", subtype="PCM_16")
        buf.seek(0)

        resp = requests.post(
            f"{args.api_base.rstrip('/')}/audio/transcriptions",
            headers=headers,
            files={"file": ("chunk.wav", buf, "audio/wav")},
            data={"model": args.model, "language": args.language, "response_format": "verbose_json"},
            timeout=args.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        base_ms = int(round(offset / sr * 1000))

        for s in data.get("segments", []):
            text = (s.get("text") or "").strip()
            if not text:
                continue
            segments.append(
                {
                    "startMs": base_ms + int(round(float(s["start"]) * 1000)),
                    "endMs": base_ms + int(round(float(s["end"]) * 1000)),
                    "text": text,
                    "speakerLabel": None,
                }
            )

    return {
        "audio": str(args.audio),
        "backend": "openai",
        "model": args.model,
        "chunkSeconds": args.chunk_seconds,
        "segments": segments,
    }


# ------------------------------------------------------------------ main

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ASR spike: audio -> timestamped segments")
    p.add_argument("--backend", choices=["mock", "openai"], default="mock")
    p.add_argument("--audio", type=Path, help="输入音频，mock 后端不需要")
    p.add_argument("--out", type=Path, required=True, help="输出预测 JSON")

    # 通用
    p.add_argument("--language", default="zh")
    p.add_argument("--model", help="Model name on the OpenAI-compatible server")

    # mock
    p.add_argument("--golden", type=Path, help="mock 后端读取的标注文件")
    p.add_argument("--mock-audio", default="sample.wav", help="mock 只回放该 audio 的标注")
    p.add_argument("--mock-cer", type=float, default=0.10, help="注入的字符错误率")
    p.add_argument("--mock-jitter-ms", type=float, default=120.0, help="边界抖动标准差")
    p.add_argument("--mock-drop-rate", type=float, default=0.03, help="漏检比例")
    p.add_argument("--mock-false-positives", type=int, default=2, help="插入的误检条数")
    p.add_argument("--seed", type=int, default=42)

    # openai
    p.add_argument("--api-base", default="http://localhost:8000/v1")
    p.add_argument("--api-key", default=None)
    p.add_argument("--chunk-seconds", type=float, default=30.0)
    p.add_argument("--timeout", type=float, default=120.0)

    return p


def main() -> int:
    args = build_parser().parse_args()

    if args.backend == "mock":
        if not args.golden:
            sys.exit("mock 后端需要 --golden 指向标注文件")
        result = run_mock(args)
    else:
        if not args.audio:
            sys.exit("需要 --audio")
        if not args.model:
            sys.exit("openai backend requires --model")
        result = run_openai(args)

    write_prediction(args.out, result)
    print(f"{len(result['segments'])} 段写到 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

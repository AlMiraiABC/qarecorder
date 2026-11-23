#!/usr/bin/env python3
"""把逐句 TTS 生成的 wav 拼成一段连续音频，并输出带精确时间标注的 golden.jsonl。

TTS 合成时可以精确控制每句的时长与间隔，因此标注无需人工打轴。
用途是验证管线（VAD 分段、时间戳对齐、评测链路）能跑通，
**不能用来评估真实场景的识别质量**——合成语音太干净了。

用法：
  1. 用系统语音逐句生成 seg_0001.wav / seg_0001.txt 到某个目录（见 README）
  2. python build_tts_sample.py --indir tts-parts --out-audio sample/tts.wav \
       --out-golden sample/tts_golden.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (ValueError, OSError):
            pass


def read_wav(path: Path) -> tuple[wave._wave_params, bytes]:
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1:
            raise SystemExit(f"{path.name}: 需要 16bit 单声道，实际 {w.getsampwidth() * 8}bit/{w.getnchannels()}ch")
        return w.getparams(), w.readframes(w.getnframes())


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--indir", type=Path, required=True, help="含 seg_XXXX.wav 与同名 .txt 的目录")
    p.add_argument("--out-audio", type=Path, required=True)
    p.add_argument("--out-golden", type=Path, required=True)
    p.add_argument("--audio-name", default="tts.wav", help="写入 golden 的 audio 字段")
    p.add_argument("--lead-ms", type=int, default=800, help="开头静音，模拟开口前的环境音")
    p.add_argument("--gap-ms", type=int, default=400, help="句间静音")
    args = p.parse_args()

    wavs = sorted(args.indir.glob("seg_*.wav"))
    if not wavs:
        raise SystemExit(f"{args.indir} 下没有 seg_*.wav")

    base_params = None
    sr = None
    pieces: list[tuple[int, bytes, str]] = []  # (frames, data, text)
    for wav_path in wavs:
        txt_path = wav_path.with_suffix(".txt")
        if not txt_path.exists():
            raise SystemExit(f"缺少对应文本：{txt_path.name}")
        text = txt_path.read_text(encoding="utf-8").strip()

        params, frames = read_wav(wav_path)
        if base_params is None:
            base_params = params
            sr = params.framerate
        elif params.framerate != sr:
            raise SystemExit(f"{wav_path.name}: 采样率 {params.framerate} 与首句 {sr} 不一致")

        pieces.append((len(frames) // 2, frames, text))

    assert sr is not None and base_params is not None
    samples_per_ms = sr / 1000.0
    lead_frames = int(args.lead_ms * samples_per_ms)
    gap_frames = int(args.gap_ms * samples_per_ms)
    silence_gap = b"\x00\x00" * gap_frames

    out = bytearray(b"\x00\x00" * lead_frames)
    golden = []
    cursor_ms = args.lead_ms

    for n, (n_samples, frames, text) in enumerate(pieces):
        duration_ms = int(round(n_samples / samples_per_ms))
        start_ms = cursor_ms
        end_ms = start_ms + duration_ms
        golden.append(
            {
                "audio": args.audio_name,
                "startMs": start_ms,
                "endMs": end_ms,
                "text": text,
                "speakerLabel": "spk0",
            }
        )
        out += frames
        cursor_ms = end_ms
        if n != len(pieces) - 1:
            out += silence_gap
            cursor_ms += args.gap_ms

    args.out_audio.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(args.out_audio), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(bytes(out))

    with args.out_golden.open("w", encoding="utf-8", newline="\n") as f:
        for row in golden:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    total_sec = len(out) / 2 / sr
    print(f"音频 {args.out_audio}：{total_sec:.1f}s，{len(golden)} 句")
    print(f"标注 {args.out_golden}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

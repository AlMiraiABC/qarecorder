"""把本地录音分片上传到服务端，可选等它转写完。

命令行录素材时不用手点网页：

    python upload.py D:\\rec\\segmented_1.wav --wait
    python upload.py rec.wav --start-at "2026-11-23T17:02:00" --wait

起点时间的默认值是「文件修改时间减去音频时长」，因为录音文件多在停止录制时落盘。
WAV 能读出时长，其它格式读不到就只能退回「修改时间 = 结束时间」的粗略估算。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
import wave
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

DEFAULT_BASE = "http://127.0.0.1:8000"


def _call(
    method: str,
    base: str,
    token: str,
    path: str,
    *,
    body: Any = None,
    content_type: str = "application/json",
    timeout: float = 120,
) -> dict[str, Any]:
    data: bytes | None = None
    if body is not None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        f"{base}{path}",
        data=data,
        method=method,
        headers={"Authorization": f"Bearer {token}", "Content-Type": content_type},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            return dict(json.loads(raw.decode("utf-8"))) if raw else {}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise SystemExit(f"请求失败 {path}：HTTP {exc.code} {detail}") from exc
    except urllib.error.URLError as exc:
        raise SystemExit(f"连不上 {base}：{exc.reason}（服务起了吗？）") from exc


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wav_duration_ms(path: Path) -> int | None:
    try:
        with wave.open(str(path), "rb") as fh:
            frames, rate = fh.getnframes(), fh.getframerate()
    except (wave.Error, EOFError, OSError):
        return None
    return int(frames * 1000 / rate) if rate else None


def _wait_done(
    base: str, token: str, audio_id: int, duration_ms: int | None, poll_s: float
) -> list[dict[str, Any]]:
    previous = -1
    stable = 0
    started = time.time()
    while time.time() - started < 1800:
        rows = _fetch_all(base, token, audio_id)
        tip = rows[-1]["audioEndOffset"] if rows else 0
        if rows:
            print(f"  已转写 {len(rows)} 句，覆盖到 {tip / 1000:.1f}s", flush=True)
        reached_end = duration_ms is not None and tip >= duration_ms - 2000
        if reached_end or (tip == previous and tip > 0):
            stable += 1
        else:
            stable = 0
        previous = max(previous, tip)
        if rows and stable >= 2:
            return rows
        time.sleep(poll_s)
    raise SystemExit("等待转写超时（30 分钟）")


def _fetch_all(base: str, token: str, audio_id: int) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    cursor: int | None = None
    for _ in range(500):
        query = f"/v1/transcripts?limit=200{f'&cursor={cursor}' if cursor else ''}"
        page = _call("GET", base, token, query)
        items.extend(t for t in page.get("items", []) if t.get("audioSourceId") == audio_id)
        cursor = page.get("nextCursor")
        if not cursor:
            return items
    raise SystemExit("转写条数超过 10 万，疑似分页没有推进")


def upload(
    path: Path,
    *,
    base: str,
    token: str,
    start_at: datetime | None,
    metadata: dict[str, Any] | None,
) -> int:
    stat = path.stat()
    duration_ms = wav_duration_ms(path)
    mtime = datetime.fromtimestamp(stat.st_mtime)
    start = start_at or (mtime - timedelta(milliseconds=duration_ms) if duration_ms else mtime)
    print(
        f"{path.name}  {stat.st_size / 1024 / 1024:.1f} MB  起点 {start:%Y-%m-%d %H:%M:%S}",
        flush=True,
    )

    digest = _sha256(path)
    created = _call(
        "POST",
        base,
        token,
        "/v1/audio-sources",
        body={
            "absolute_start_date_time": start.isoformat(),
            "absolute_end_date_time": mtime.isoformat(),
            "metadata": metadata or {"fileName": path.name, "sizeBytes": stat.st_size},
        },
    )
    audio_id = int(created["id"])
    part_size = int(created["partSize"])
    total = (stat.st_size + part_size - 1) // part_size
    print(f"audioId={audio_id}  {total} 片 × {part_size / 1024 / 1024:.0f} MB", flush=True)

    with path.open("rb") as fh:
        for n in range(1, total + 1):
            blob = fh.read(part_size)
            if not blob:
                raise SystemExit(f"第 {n} 片为空，文件在上传过程中被改动？")
            _call(
                "PUT",
                base,
                token,
                f"/v1/audio-sources/{audio_id}/parts/{n}",
                body=blob,
                content_type="application/octet-stream",
                timeout=300,
            )
            if n % 20 == 0 or n == total:
                print(f"  {n}/{total}", flush=True)

    done = _call(
        "POST",
        base,
        token,
        f"/v1/audio-sources/{audio_id}/complete",
        body={"total_parts": total, "sha256": digest},
    )
    print(f"提交完成 jobId={done.get('jobId')}", flush=True)
    return audio_id


def main() -> int:
    parser = argparse.ArgumentParser(description="上传录音并（可选）等转写完成")
    parser.add_argument("file", type=Path, help="本地音频文件")
    parser.add_argument("--base-url", default=DEFAULT_BASE)
    parser.add_argument("--token", default="dev-token")
    parser.add_argument(
        "--start-at",
        type=datetime.fromisoformat,
        help="录音起始的绝对时间，ISO 格式；省略则按 mtime 减音频时长估算",
    )
    parser.add_argument("--wait", action="store_true", help="阻塞到转写出结果")
    parser.add_argument("--poll", type=float, default=15.0, help="轮询间隔秒数")
    args = parser.parse_args()

    if not args.file.is_file():
        raise SystemExit(f"找不到文件：{args.file}")

    audio_id = upload(
        args.file,
        base=args.base_url,
        token=args.token,
        start_at=args.start_at,
        metadata=None,
    )
    if args.wait:
        rows = _wait_done(
            args.base_url,
            args.token,
            audio_id,
            wav_duration_ms(args.file),
            args.poll,
        )
        print(f"转写完成 {len(rows)} 句，audioId={audio_id}", flush=True)
    else:
        print(f"audioId={audio_id}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

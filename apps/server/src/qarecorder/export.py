"""导出产物生成。

产物结构与 [M6](../docs/plan/M6.md) 对齐：

    manifest.json          导出时间、筛选条件、条数、字段说明、单源清单
    transcripts.jsonl      一行一条：时间、文本、说话人、音频定位
    speakers.json          人员库快照（含 isPlaceholder）
    audio/{sourceId}/      原始音频（includeAudio=true 时）
    sources/{sourceId}/    srt / vtt 字幕，时间轴是**音频内偏移**

字幕用音频内偏移而不是绝对时间：字幕播放器从 0 开始计时，喂绝对时间会整体错位。
需要绝对时间的场景（跨多段录音的连续时间线）用 transcripts.jsonl。

`transcripts.jsonl` 而不是 JSON 数组：几十万条时一次性在内存里拼数组会翻倍占用，
逐行写也让下游能流式处理。
"""

from __future__ import annotations

import asyncio
import io
import json
import zipfile
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from qarecorder.repositories import (
    AsyncJob,
    AsyncJobRepo,
    AudioSource,
    AudioSourceRepo,
    SpeakerRepo,
    SttTextRepo,
    TranscriptItem,
)
from qarecorder.storage import AudioStore

DEFAULT_TTL = timedelta(days=7)
# 单次导出上限 20 GB：超出提示分段导出（M6）
DEFAULT_MAX_BYTES = 20 * 1024**3
PAGE_SIZE = 500

FIELD_DOCS = {
    "audioSourceId": "音频源 id",
    "text": "转写文本",
    "absoluteStartDateTime": "绝对时间起点（ISO 8601，含时区）",
    "absoluteEndDateTime": "绝对时间终点",
    "audioStartOffset": "相对音频起点的偏移，毫秒",
    "audioEndOffset": "相对音频起点的结束偏移，毫秒",
    "speakerId": "说话人 id，未归属时为 null",
    "speakerLabel": "原始聚类标签（A/B/…），未标注时为 null",
    "isPlaceholder": "true 表示未命名占位说话人，名字是自动生成的",
}


class ExportTooLargeError(Exception):
    """单次导出超过上限。提示分段导出，而不是静默截断。"""


def _srt_time(ms: int) -> str:
    hours, rest = divmod(max(0, ms), 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    seconds, millis = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def _vtt_time(ms: int) -> str:
    return _srt_time(ms).replace(",", ".")


def build_srt(items: list[TranscriptItem]) -> str:
    lines: list[str] = []
    for index, item in enumerate(items, start=1):
        lines.append(str(index))
        lines.append(f"{_srt_time(item.audio_start_offset)} --> {_srt_time(item.audio_end_offset)}")
        lines.append(item.text)
        lines.append("")
    return "\n".join(lines)


def build_vtt(items: list[TranscriptItem]) -> str:
    lines = ["WEBVTT", ""]
    for item in items:
        lines.append(f"{_vtt_time(item.audio_start_offset)} --> {_vtt_time(item.audio_end_offset)}")
        lines.append(item.text)
        lines.append("")
    return "\n".join(lines)


def transcript_line(item: TranscriptItem) -> str:
    return json.dumps(
        {
            "id": item.id,
            "audioSourceId": item.audio_source_id,
            "text": item.text,
            "absoluteStartDateTime": item.absolute_start.isoformat(),
            "absoluteEndDateTime": item.absolute_end.isoformat(),
            "audioStartOffset": item.audio_start_offset,
            "audioEndOffset": item.audio_end_offset,
            "speakerId": item.speaker_id,
            "speakerLabel": item.speaker_label,
        },
        ensure_ascii=False,
    )


@dataclass
class ExportResult:
    data: bytes
    size_bytes: int


class ExportWorker:
    def __init__(
        self,
        *,
        jobs: AsyncJobRepo,
        audio_repo: AudioSourceRepo,
        stt_repo: SttTextRepo,
        store: AudioStore,
        speakers: SpeakerRepo | None = None,
        ttl: timedelta = DEFAULT_TTL,
        max_bytes: int = DEFAULT_MAX_BYTES,
        logger: Any = None,
    ) -> None:
        self.jobs = jobs
        self.audio_repo = audio_repo
        self.stt_repo = stt_repo
        self.store = store
        self.speakers = speakers
        self.ttl = ttl
        self.max_bytes = max_bytes
        self.logger = logger

    def _log(self, message: str, **fields: Any) -> None:
        if self.logger is not None:
            self.logger.info(message, **fields)

    async def run_once(self) -> bool:
        job = await self.jobs.claim_next()
        if job is None:
            return False

        try:
            if job.job_type != "export":
                raise ValueError(f"暂不支持的作业类型：{job.job_type}")
            await self._export(job)
            self._log("export done", job_id=job.id)
        except Exception as exc:
            await self.jobs.mark_failed(job_id=job.id, error=f"{type(exc).__name__}: {exc}")
            self._log("export failed", job_id=job.id, error=str(exc))
        return True

    async def drain(self, *, max_rounds: int = 100) -> int:
        handled = 0
        for _ in range(max_rounds):
            if not await self.run_once():
                break
            handled += 1
        return handled

    async def run_forever(self, *, poll_interval: float = 2.0) -> None:
        while True:
            if not await self.run_once():
                await asyncio.sleep(poll_interval)

    async def _all_transcripts(
        self, *, user_id: int, from_: datetime | None, to: datetime | None
    ) -> list[TranscriptItem]:
        """翻页取全量。原先写死 limit=10_000，超过就静默截断，导出条数对不上。"""
        out: list[TranscriptItem] = []
        cursor: int | None = None
        while True:
            page, cursor = await self.stt_repo.list_transcripts(
                user_id=user_id, from_=from_, to=to, cursor=cursor, limit=PAGE_SIZE
            )
            out.extend(page)
            if cursor is None or not page:
                return out

    async def collect(
        self, *, user_id: int, payload: dict[str, Any]
    ) -> list[tuple[AudioSource, list[TranscriptItem]]]:
        from_ = _parse_time(payload.get("from"))
        to = _parse_time(payload.get("to"))
        sources = await self.audio_repo.select_by_range(
            user_id=user_id, from_=from_, to=to
        )
        if not sources:
            return []

        wanted = {source.id for source in sources}
        by_source: dict[int, list[TranscriptItem]] = {}
        for item in await self._all_transcripts(user_id=user_id, from_=from_, to=to):
            if item.audio_source_id in wanted:
                by_source.setdefault(item.audio_source_id, []).append(item)

        return [(source, by_source[source.id]) for source in sources if source.id in by_source]

    async def _speaker_snapshot(self, *, user_id: int) -> list[dict[str, Any]]:
        if self.speakers is None:
            return []
        speakers = await self.speakers.list(user_id=user_id)
        return [
            {
                "id": s.id,
                "name": s.name,
                "isPlaceholder": s.is_placeholder,
            }
            for s in speakers
        ]

    async def _estimate_bytes(
        self, sources: list[AudioSource], include_audio: bool
    ) -> int:
        if not include_audio:
            return 0
        return sum(source.size_bytes or 0 for source in sources)

    async def build(
        self,
        *,
        user_id: int,
        payload: dict[str, Any],
        on_progress: Callable[[int], Awaitable[None]] | None = None,
    ) -> ExportResult:
        grouped = await self.collect(user_id=user_id, payload=payload)
        include_audio = bool(payload.get("includeAudio", True))

        estimated = await self._estimate_bytes([s for s, _ in grouped], include_audio)
        if estimated > self.max_bytes:
            raise ExportTooLargeError(
                f"本次导出约 {estimated / 1024**3:.1f} GB，超过单次上限 "
                f"{self.max_bytes / 1024**3:.0f} GB，请按时间范围分段导出"
            )

        buffer = io.BytesIO()
        source_entries: list[dict[str, Any]] = []
        transcript_count = 0
        total_sources = len(grouped)

        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            jsonl_parts: list[str] = []
            for index, (source, items) in enumerate(grouped, start=1):
                transcript_count += len(items)
                folder = f"sources/{source.id}"
                archive.writestr(f"{folder}/{source.id}.srt", build_srt(items).encode("utf-8"))
                archive.writestr(f"{folder}/{source.id}.vtt", build_vtt(items).encode("utf-8"))
                jsonl_parts.extend(transcript_line(i) for i in items)

                audio_name: str | None = None
                if include_audio and source.path:
                    data = await self.store.get_object_bytes(key=source.path)
                    if data is not None:
                        audio_name = f"audio/{source.id}/{source.id}.audio"
                        archive.writestr(audio_name, data)

                source_entries.append(
                    {
                        "audioSourceId": source.id,
                        "absoluteStartDateTime": source.absolute_start_datetime.isoformat(),
                        "absoluteEndDateTime": source.absolute_end_datetime.isoformat(),
                        "transcriptCount": len(items),
                        "audioFile": audio_name,
                    }
                )
                # progress 按已处理音频源数计量（M6），留 1% 给收尾
                if on_progress is not None and total_sources:
                    await on_progress(min(99, index * 100 // total_sources))

            archive.writestr("transcripts.jsonl", "\n".join(jsonl_parts) + ("\n" if jsonl_parts else ""))
            archive.writestr(
                "speakers.json",
                json.dumps(
                    await self._speaker_snapshot(user_id=user_id),
                    ensure_ascii=False,
                    indent=2,
                ).encode("utf-8"),
            )
            archive.writestr(
                "manifest.json",
                json.dumps(
                    {
                        "exportedAt": datetime.now(UTC).isoformat(),
                        "filter": {
                            "from": payload.get("from"),
                            "to": payload.get("to"),
                            "includeAudio": include_audio,
                        },
                        "sourceCount": len(source_entries),
                        "transcriptCount": transcript_count,
                        "fields": FIELD_DOCS,
                        "sources": source_entries,
                    },
                    ensure_ascii=False,
                    indent=2,
                ).encode("utf-8"),
            )

        data = buffer.getvalue()
        if len(data) > self.max_bytes:
            raise ExportTooLargeError(
                f"产物 {len(data) / 1024**3:.1f} GB 超过单次上限 {self.max_bytes / 1024**3:.0f} GB"
            )
        return ExportResult(data=data, size_bytes=len(data))

    async def _export(self, job: AsyncJob) -> None:
        async def report(progress: int) -> None:
            await self.jobs.set_progress(job_id=job.id, progress=progress)

        result = await self.build(user_id=job.user_id, payload=job.payload, on_progress=report)
        key = f"{job.user_id}/exports/{job.id}.zip"
        await self.store.put_object(key=key, data=result.data)
        await self.jobs.mark_done(
            job_id=job.id,
            result_path=key,
            size_bytes=result.size_bytes,
            expires_at=datetime.now(UTC) + self.ttl,
        )


class ExportExpirySweeper:
    """到点删除过期的导出产物。

    只写 `expires_at` 而不删对象，等于承诺 7 天保留却永久留存——
    导出的 zip 里有全量原始音频，这是隐私上最不能接受的形态。
    """

    def __init__(
        self,
        *,
        jobs: AsyncJobRepo,
        store: AudioStore,
        logger: Any = None,
        batch: int = 100,
    ) -> None:
        self.jobs = jobs
        self.store = store
        self.logger = logger
        self.batch = batch

    async def run_once(self) -> bool:
        expired = await self.jobs.claim_expired(limit=self.batch)
        if not expired:
            return False
        for job in expired:
            if job.result_path:
                await self.store.delete_object(key=job.result_path)
            if self.logger is not None:
                self.logger.info("export expired", job_id=job.id)
        return True

    async def run_forever(self, *, poll_interval: float = 600.0) -> None:
        while True:
            if not await self.run_once():
                await asyncio.sleep(poll_interval)


def _parse_time(value: Any) -> datetime | None:
    if not value:
        return None
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))

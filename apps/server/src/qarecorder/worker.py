"""转写 worker。

取一个任务 → 读音频 → 解码 → VAD + ASR → 写 stt_text → 更新任务状态。
CPU 密集的解码与识别都丢到线程池，避免阻塞事件循环里的 HTTP 请求。

失败重试 3 次后置 failed，`last_error` 保留原因而不是静默丢弃。
"""

from __future__ import annotations

import asyncio
import functools
import io
from collections.abc import Awaitable, Callable
from typing import Any

from qarecorder.audio import Vad
from qarecorder.repositories import (
    AudioSourceRepo,
    SttTextRepo,
    TranscriptionJob,
    TranscriptionJobRepo,
    drafts_to_rows,
)
from qarecorder.storage import AudioStore
from qarecorder.transcribe import Asr, transcribe_audio

SAMPLE_RATE = 16_000


class TranscriptionWorker:
    def __init__(
        self,
        *,
        jobs: TranscriptionJobRepo,
        audio_repo: AudioSourceRepo,
        stt_repo: SttTextRepo,
        store: AudioStore,
        asr: Asr,
        vad: Vad,
        max_attempts: int = 3,
        logger: Any = None,
        on_transcribed: Callable[[int, int], Awaitable[None]] | None = None,
    ) -> None:
        self.jobs = jobs
        self.audio_repo = audio_repo
        self.stt_repo = stt_repo
        self.store = store
        self.asr = asr
        self.vad = vad
        self.max_attempts = max_attempts
        self.logger = logger
        # 转写落地后通知检索层重建索引；不回灌会搜不到刚上传的内容
        self.on_transcribed = on_transcribed

    def _log(self, message: str, **fields: Any) -> None:
        if self.logger is not None:
            self.logger.info(message, **fields)

    async def run_once(self) -> bool:
        """处理一个任务。返回 False 表示当前没有待处理任务。"""
        async with self.jobs.claim() as job:
            if job is None:
                return False

            try:
                if job.attempts > self.max_attempts:
                    raise RuntimeError("Interrupted transcription exhausted retry limit")
                processing = asyncio.create_task(self._process(job))
                try:
                    count = await asyncio.shield(processing)
                except asyncio.CancelledError:
                    # to_thread 无法取消：等底层推理和写入结束才释放任务锁。
                    try:
                        await processing
                    except Exception as exc:
                        self._log("interrupted transcription failed", job_id=job.id, error=str(exc))
                    raise
                await self.jobs.mark_done(job_id=job.id)
                self._log("transcription done", job_id=job.id, rows=count)
                await self._notify_transcribed(job)
            except Exception as exc:  # 任何异常都要落到任务表，不能静默
                status = await self.jobs.mark_retry(
                    job_id=job.id, error=f"{type(exc).__name__}: {exc}", max_attempts=self.max_attempts
                )
                self._log("transcription failed", job_id=job.id, status=status, error=str(exc))
            return True

    async def _notify_transcribed(self, job: TranscriptionJob) -> None:
        """索引失败不能把已成功的转写拖成失败：否则一次 embedding 故障会导致重复转写。"""
        if self.on_transcribed is None:
            return
        try:
            await self.on_transcribed(job.user_id, job.audio_source_id)
        except Exception as exc:
            self._log("reindex failed", job_id=job.id, error=f"{type(exc).__name__}: {exc}")

    async def run_forever(self, *, poll_interval: float = 2.0) -> None:
        while True:
            worked = await self.run_once()
            if not worked:
                await asyncio.sleep(poll_interval)

    async def _process(self, job: TranscriptionJob) -> int:
        source = await self.audio_repo.get(user_id=job.user_id, audio_id=job.audio_source_id)
        if source is None:
            raise RuntimeError(f"音频源 {job.audio_source_id} 不存在")
        if source.status != "ready" or not source.path:
            raise RuntimeError(f"音频源状态为 {source.status}，无法转写")

        data = await self.store.get_object_bytes(key=source.path)
        if data is None:
            raise RuntimeError(f"对象存储中找不到 {source.path}")

        # 短录音整段解码（结果与逐窗口一致到毫秒），长录音流式，
        # 避免 8 小时目标的 PCM（约 1.8 GB）把进程撑爆
        drafts = await asyncio.to_thread(
            functools.partial(
                transcribe_audio,
                io.BytesIO(data),
                vad=self.vad,
                asr=self.asr,
            )
        )
        rows = drafts_to_rows(drafts, audio_absolute_start=source.absolute_start_datetime)
        return await self.stt_repo.replace_for_audio(
            user_id=job.user_id, audio_source_id=job.audio_source_id, rows=rows
        )

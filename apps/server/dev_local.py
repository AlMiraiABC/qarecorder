"""无依赖本地开发服务。

用内存仓储与内存对象存储 + 真实 ASR 起一个可用的服务，不需要 Docker、
不需要 PostgreSQL、不需要 MinIO。数据在进程退出后丢失，仅供本地调试与演示。

    cd apps/server
    .venv/Scripts/python dev_local.py

然后用浏览器打开 tools/ 下的页面操作。
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import Any, Protocol

import uvicorn

from qarecorder.actions import ActionExecutor
from qarecorder.audio import SileroVad
from qarecorder.config import Settings
from qarecorder.export import ExportWorker
from qarecorder.generation import ExtractiveGenerator
from qarecorder.main import Resources, create_app
from qarecorder.purge import PurgeWorker
from qarecorder.repositories import (
    InMemoryAsyncJobRepo,
    InMemoryAudioSourceRepo,
    InMemoryChatRepo,
    InMemoryPendingActionRepo,
    InMemoryPurgeTaskRepo,
    InMemorySpeakerRepo,
    InMemorySttTextRepo,
    InMemoryTagRepo,
    InMemoryTerminologyRepo,
    InMemoryTranscriptionJobRepo,
)
from qarecorder.retrieval import InMemoryVectorIndex, SearchService, create_embedder
from qarecorder.storage import InMemoryStore
from qarecorder.transcribe import create_asr
from qarecorder.worker import TranscriptionWorker

HOST = "127.0.0.1"
PORT = 8000


class BackgroundWorker(Protocol):
    async def run_forever(self, *, poll_interval: float = 2.0) -> None: ...


def build_app() -> tuple[Any, list[BackgroundWorker]]:
    settings = Settings(
        api_token="dev-token",
        upload_part_size=1024 * 1024,
        cors_origins=["*"],
        # 中文默认时区：时间意图解析的「今天/昨天」按本地自然日算
        timezone="Asia/Shanghai",
    )
    stt_repo = InMemorySttTextRepo()
    store = InMemoryStore()
    audio_repo = InMemoryAudioSourceRepo()
    terminology = InMemoryTerminologyRepo()
    tag_repo = InMemoryTagRepo()
    speaker_repo = InMemorySpeakerRepo(stt_repo)
    embedder = create_embedder(settings)
    search_service: SearchService | None = None
    index = None
    if embedder is not None:
        index = InMemoryVectorIndex(model_id=embedder.model_id, dim=embedder.dim)
        search_service = SearchService(
            embedder=embedder,
            index=index,
            stt_repo=stt_repo,
            terminology=terminology,
            decay_alpha=settings.search_decay_alpha,
            decay_tau_days=settings.search_decay_tau_days,
        )

    res = Resources(
        audio_repo=audio_repo,
        stt_repo=stt_repo,
        jobs=InMemoryTranscriptionJobRepo(),
        store=store,
        asr=create_asr(settings),
        vad=SileroVad(
            min_silence_ms=settings.vad_min_silence_ms, model_path=settings.vad_onnx_path,
        ),
        search=search_service,
        purge_tasks=InMemoryPurgeTaskRepo(),
        export_jobs=InMemoryAsyncJobRepo(),
        terminology=terminology,
        tags=tag_repo,
        speakers=speaker_repo,
        chat=InMemoryChatRepo(),
        actions=InMemoryPendingActionRepo(),
        action_executor=ActionExecutor(speakers=speaker_repo, tags=tag_repo),
        generator=ExtractiveGenerator(),
    )
    app = create_app(settings, resources=res)

    workers: list[BackgroundWorker] = [
        TranscriptionWorker(
            jobs=res.jobs,
            audio_repo=audio_repo,
            stt_repo=stt_repo,
            store=store,
            asr=res.asr,
            vad=res.vad,
            on_transcribed=_reindex_hook(search_service),
        ),
        PurgeWorker(tasks=res.purge_tasks, store=store, index=index),
        ExportWorker(
            jobs=res.export_jobs,
            audio_repo=audio_repo,
            stt_repo=stt_repo,
            store=store,
            speakers=speaker_repo,
        ),
    ]
    return app, workers


def _reindex_hook(service: SearchService | None):
    if service is None:
        return None

    async def _notify(user_id: int, _audio_source_id: int) -> None:
        service.invalidate(user_id=user_id)

    return _notify


async def serve() -> None:
    app, workers = build_app()
    tasks = [asyncio.create_task(w.run_forever(poll_interval=1.0)) for w in workers]
    print(f"dev server: http://{HOST}:{PORT}  token=dev-token")
    print("页面: tools/dev-console.html、timeline.html、search.html、annotate.html、library.html")
    try:
        await uvicorn.Server(
            uvicorn.Config(app, host=HOST, port=PORT, log_level="warning")
        ).serve()
    finally:
        for task in tasks:
            task.cancel()
        for task in tasks:
            with suppress(asyncio.CancelledError):
                await task


if __name__ == "__main__":
    with suppress(KeyboardInterrupt):
        asyncio.run(serve())

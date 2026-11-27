"""应用入口。

    uvicorn qarecorder.main:app --reload
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from datetime import timedelta

import asyncpg
from fastapi import FastAPI

from .actions import ActionExecutor
from .api import (
    actions,
    audio,
    chat,
    deletion,
    errors,
    health,
    jobs,
    search,
    speakers,
    tags,
    terminology,
    transcript,
)
from .audio import SileroVad, Vad
from .config import Settings
from .export import ExportExpirySweeper, ExportWorker
from .generation import ExtractiveGenerator, Generator, OpenAICompatGenerator
from .purge import PurgeWorker
from .repositories import (
    AsyncJobRepo,
    AudioSourceRepo,
    ChatRepo,
    PendingActionRepo,
    PgAsyncJobRepo,
    PgAudioSourceRepo,
    PgChatRepo,
    PgPendingActionRepo,
    PgPurgeTaskRepo,
    PgSpeakerRepo,
    PgSttTextRepo,
    PgTagRepo,
    PgTerminologyRepo,
    PgTranscriptionJobRepo,
    PurgeTaskRepo,
    SpeakerRepo,
    SttTextRepo,
    TagRepo,
    TerminologyRepo,
    TranscriptionJobRepo,
)
from .retrieval import (
    FastEmbedEmbedder,
    InMemoryVectorIndex,
    LexicalReranker,
    QdrantVectorIndex,
    SearchService,
)
from .storage import AudioStore, S3Store
from .transcribe import Asr, Qwen3Asr
from .worker import TranscriptionWorker

openapi_tags = [
    {"name": "basic", "description": "健康检查与当前用户"},
    {"name": "audio", "description": "音频源与分片上传"},
    {"name": "transcript", "description": "转写与回放定位"},
    {"name": "speaker", "description": "说话人与声纹"},
    {"name": "tag", "description": "标签"},
    {"name": "terminology", "description": "术语库"},
    {"name": "search", "description": "检索"},
    {"name": "chat", "description": "智能体会话"},
    {"name": "deletion", "description": "批量删除"},
    {"name": "export", "description": "导出与异步任务"},
]


@dataclass
class Resources:
    """运行期依赖。全部注入时不连任何外部服务，供测试使用。"""

    audio_repo: AudioSourceRepo
    stt_repo: SttTextRepo
    jobs: TranscriptionJobRepo
    store: AudioStore
    asr: Asr
    vad: Vad
    # 缺省为 None：没有向量模型时 /v1/search 返回 501，而不是假装能检索
    search: SearchService | None = None
    # 跨库删除任务队列；为 None 时 /v1/deletions 只允许 dryRun
    purge_tasks: PurgeTaskRepo | None = None
    # 异步任务（导出）；为 None 时 /v1/jobs 返回 501
    export_jobs: AsyncJobRepo | None = None
    # 术语表；为 None 时 /v1/terminology 返回 501，检索也不做精确召回
    terminology: TerminologyRepo | None = None
    # 标签；为 None 时 /v1/tags 返回 501，transcripts?tagId= 也不可用
    tags: TagRepo | None = None
    # 说话人；为 None 时 /v1/speakers 返回 501
    speakers: SpeakerRepo | None = None
    # 会话与待确认动作；为 None 时 /v1/chat 与 /v1/actions 返回 501
    chat: ChatRepo | None = None
    actions: PendingActionRepo | None = None
    action_executor: ActionExecutor | None = None
    # 答案生成；为 None 时 chat 退化为片段列表
    generator: Generator | None = None


def _build_generator(settings: Settings) -> Generator:
    if settings.llm_base_url and settings.llm_api_key:
        return OpenAICompatGenerator(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            timeout=settings.llm_timeout_seconds,
        )
    return ExtractiveGenerator()


def _build_real_resources(settings: Settings, pool: asyncpg.Pool, s3: S3Store) -> Resources:
    stt_repo = PgSttTextRepo(pool)
    terminology_repo = PgTerminologyRepo(pool)
    tag_repo = PgTagRepo(pool)
    speaker_repo = PgSpeakerRepo(pool)
    chat_repo = PgChatRepo(pool)
    action_repo = PgPendingActionRepo(pool)
    search_service: SearchService | None = None
    if settings.embedding_model:
        embedder = FastEmbedEmbedder(
            settings.embedding_model,
            cache_dir=settings.embedding_cache_dir or None,
            local_files_only=settings.embedding_local_files_only,
        )
        search_service = SearchService(
            embedder=embedder,
            index=(
                QdrantVectorIndex(
                    url=settings.qdrant_url,
                    model_id=embedder.model_id,
                    dim=embedder.dim,
                )
                if settings.search_vector_store.lower() == "qdrant"
                else InMemoryVectorIndex(model_id=embedder.model_id, dim=embedder.dim)
            ),
            stt_repo=stt_repo,
            terminology=terminology_repo,
            decay_alpha=settings.search_decay_alpha,
            decay_tau_days=settings.search_decay_tau_days,
            reranker=LexicalReranker(),
        )

    return Resources(
        audio_repo=PgAudioSourceRepo(pool),
        stt_repo=stt_repo,
        jobs=PgTranscriptionJobRepo(pool),
        store=s3,
        asr=Qwen3Asr(
            settings.asr_model,
            aligner_name=settings.asr_aligner_model,
            device=settings.asr_device,
            compute_type=settings.asr_compute_type,
        ),
        vad=SileroVad(min_silence_ms=settings.vad_min_silence_ms),
        search=search_service,
        purge_tasks=PgPurgeTaskRepo(pool),
        export_jobs=PgAsyncJobRepo(pool),
        terminology=terminology_repo,
        tags=tag_repo,
        speakers=speaker_repo,
        chat=chat_repo,
        actions=action_repo,
        action_executor=ActionExecutor(speakers=speaker_repo, tags=tag_repo),
        generator=_build_generator(settings),
    )


def _reindex_hook(
    search_service: SearchService | None,
) -> Callable[[int, int], Awaitable[None]] | None:
    if search_service is None:
        return None

    async def _notify(user_id: int, _audio_source_id: int) -> None:
        search_service.invalidate(user_id=user_id)

    return _notify


def create_app(settings: Settings | None = None, *, resources: Resources | None = None) -> FastAPI:
    settings = settings or Settings()
    injected = resources is not None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if injected:
            yield
            return

        pool = await asyncpg.create_pool(
            host=settings.pg_host,
            port=settings.pg_port,
            user=settings.pg_user,
            password=settings.pg_password,
            database=settings.pg_db,
            min_size=1,
            max_size=4,
        )
        s3 = S3Store(
            endpoint=settings.s3_endpoint,
            access_key=settings.s3_access_key,
            secret_key=settings.s3_secret_key,
            bucket=settings.s3_bucket,
            region=settings.s3_region,
        )
        await s3.ensure_bucket()

        res = _build_real_resources(settings, pool, s3)
        app.state.res = res
        app.state.pool = pool

        worker_task: asyncio.Task[None] | None = None
        purge_task: asyncio.Task[None] | None = None
        export_task: asyncio.Task[None] | None = None
        expiry_task: asyncio.Task[None] | None = None
        if settings.worker_enabled:
            worker = TranscriptionWorker(
                jobs=res.jobs,
                audio_repo=res.audio_repo,
                stt_repo=res.stt_repo,
                store=res.store,
                asr=res.asr,
                vad=res.vad,
                max_attempts=settings.transcription_max_attempts,
                on_transcribed=_reindex_hook(res.search),
            )
            worker_task = asyncio.create_task(
                worker.run_forever(poll_interval=settings.worker_poll_interval)
            )

            if res.purge_tasks is not None:
                purger = PurgeWorker(
                    tasks=res.purge_tasks,
                    store=res.store,
                    index=res.search.index if res.search is not None else None,
                )
                purge_task = asyncio.create_task(
                    purger.run_forever(poll_interval=settings.worker_poll_interval)
                )

            # 导出任务也是异步的：不在这里起 worker，/v1/jobs 会永远停在 pending
            if res.export_jobs is not None:
                exporter = ExportWorker(
                    jobs=res.export_jobs,
                    audio_repo=res.audio_repo,
                    stt_repo=res.stt_repo,
                    store=res.store,
                    speakers=res.speakers,
                    ttl=timedelta(hours=settings.export_ttl_hours),
                    max_bytes=settings.export_max_bytes,
                )
                export_task = asyncio.create_task(
                    exporter.run_forever(poll_interval=settings.worker_poll_interval)
                )
                sweeper = ExportExpirySweeper(jobs=res.export_jobs, store=res.store)
                expiry_task = asyncio.create_task(
                    sweeper.run_forever(poll_interval=settings.export_sweep_interval_seconds)
                )

        try:
            yield
        finally:
            for task in (worker_task, purge_task, export_task, expiry_task):
                if task is not None:
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task
            await pool.close()

    app = FastAPI(
        title="QARecorder API",
        version="0.1.0",
        description="契约见 api/openapi.yaml，实现按 docs/plan 分期落地。",
        openapi_tags=openapi_tags,
        lifespan=lifespan,
    )
    app.state.settings = settings

    if resources is not None:
        app.state.res = resources

    if settings.cors_origins:
        from fastapi.middleware.cors import CORSMiddleware

        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    errors.register(app)
    app.include_router(health.router)
    app.include_router(audio.router)
    app.include_router(transcript.router)
    app.include_router(search.router)
    app.include_router(deletion.router)
    app.include_router(jobs.router)
    app.include_router(terminology.router)
    app.include_router(tags.router)
    app.include_router(speakers.router)
    app.include_router(chat.router)
    app.include_router(actions.router)

    return app


app = create_app()
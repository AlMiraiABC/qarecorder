"""共享测试夹具。"""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
from httpx import ASGITransport, AsyncClient

from qarecorder.audio import EnergyVad
from qarecorder.config import Settings
from qarecorder.main import Resources, create_app
from qarecorder.repositories import (
    InMemoryAudioSourceRepo,
    InMemorySttTextRepo,
    InMemoryTranscriptionJobRepo,
)
from qarecorder.storage import InMemoryStore
from qarecorder.transcribe import FakeAsr


@pytest.fixture
def settings() -> Settings:
    return Settings(
        api_token="test-token",
        # 指向不存在的端口，让健康检查稳定降级，不依赖本机是否起了服务
        pg_host="127.0.0.1",
        pg_port=1,
        qdrant_url="http://127.0.0.1:1",
        neo4j_url="http://127.0.0.1:1",
        minio_url="http://127.0.0.1:1",
        health_timeout_seconds=0.2,
        timezone="Asia/Shanghai",
        upload_part_size=4,
        upload_part_max_size=16,
        upload_max_parts=10,
        worker_enabled=False,
    )


@pytest.fixture
def audio_repo() -> InMemoryAudioSourceRepo:
    return InMemoryAudioSourceRepo()


@pytest.fixture
def stt_repo() -> InMemorySttTextRepo:
    return InMemorySttTextRepo()


@pytest.fixture
def jobs() -> InMemoryTranscriptionJobRepo:
    return InMemoryTranscriptionJobRepo()


@pytest.fixture
def store() -> InMemoryStore:
    return InMemoryStore()


@pytest.fixture
def asr() -> FakeAsr:
    return FakeAsr()


@pytest.fixture
def resources(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    jobs: InMemoryTranscriptionJobRepo,
    store: InMemoryStore,
    asr: FakeAsr,
) -> Resources:
    return Resources(
        audio_repo=audio_repo,
        stt_repo=stt_repo,
        jobs=jobs,
        store=store,
        asr=asr,
        vad=EnergyVad(),
    )


@pytest.fixture
async def client(settings: Settings, resources: Resources) -> AsyncIterator[AsyncClient]:
    app = create_app(settings, resources=resources)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.fixture
def auth_headers() -> dict[str, str]:
    return {"Authorization": "Bearer test-token"}
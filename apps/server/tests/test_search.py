"""检索：召回排序、时间衰减、过滤、以及未配置模型时的显式拒绝。

用假向量（tests/fakes.py）代替真模型，保证这些用例不依赖下载与 CPU 推理。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from fakes import CharBigramEmbedder
from httpx import ASGITransport, AsyncClient

from qarecorder.config import Settings
from qarecorder.main import Resources, create_app
from qarecorder.repositories import (
    InMemoryAudioSourceRepo,
    InMemorySttTextRepo,
    drafts_to_rows,
)
from qarecorder.retrieval import (
    InMemoryVectorIndex,
    LexicalReranker,
    SearchService,
)
from qarecorder.transcribe import SttDraft

BASE = datetime(2026, 11, 23, 1, 0, tzinfo=UTC)


async def _seed(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    *,
    texts: list[str],
    start: datetime = BASE,
    user_id: int = 1,
) -> int:
    row = await audio_repo.create(
        user_id=user_id,
        absolute_start=start,
        absolute_end=start + timedelta(minutes=5),
        metadata={},
    )
    await audio_repo.mark_ready(
        audio_id=row.id, path=f"{user_id}/{row.id}/audio", size_bytes=10, sha256="0" * 64
    )
    await stt_repo.replace_for_audio(
        user_id=user_id,
        audio_source_id=row.id,
        rows=drafts_to_rows(
            [
                SttDraft(text=t, audio_start_ms=i * 1000, audio_end_ms=i * 1000 + 900)
                for i, t in enumerate(texts)
            ],
            audio_absolute_start=start,
        ),
    )
    return row.id


def _service(stt_repo: InMemorySttTextRepo, *, now: datetime = BASE) -> SearchService:
    embedder = CharBigramEmbedder()
    return SearchService(
        embedder=embedder,
        index=InMemoryVectorIndex(model_id=embedder.model_id, dim=embedder.dim),
        stt_repo=stt_repo,
        now_fn=lambda: now,
    )


async def test_reindex_on_empty_repo_returns_zero(stt_repo: InMemorySttTextRepo) -> None:
    service = _service(stt_repo)

    assert await service.reindex(user_id=1) == 0
    assert await service.search(user_id=1, query="预算") == []


async def test_search_ranks_relevant_text_first(
    audio_repo: InMemoryAudioSourceRepo, stt_repo: InMemorySttTextRepo
) -> None:
    await _seed(
        audio_repo,
        stt_repo,
        texts=["我们下周把这个方案定下来吧", "预算我这边初步估了三十万左右", "采购流程需要两周"],
    )
    service = _service(stt_repo)

    hits = await service.search(user_id=1, query="预算大概多少钱", top_k=1)

    assert len(hits) == 1
    assert "预算" in hits[0].item.text


async def test_lexical_reranker_changes_candidate_order(
    audio_repo: InMemoryAudioSourceRepo, stt_repo: InMemorySttTextRepo
) -> None:
    await _seed(
        audio_repo,
        stt_repo,
        texts=["采购流程需要审批", "预算审批和采购流程需要走三天"],
    )
    embedder = CharBigramEmbedder()
    service = SearchService(
        embedder=embedder,
        index=InMemoryVectorIndex(model_id=embedder.model_id, dim=embedder.dim),
        stt_repo=stt_repo,
        reranker=LexicalReranker(),
        now_fn=lambda: BASE,
    )

    hits = await service.search(user_id=1, query="预算审批采购流程", top_k=2)

    assert len(hits) == 2
    assert "预算审批" in hits[0].item.text


async def test_results_are_score_descending(
    audio_repo: InMemoryAudioSourceRepo, stt_repo: InMemorySttTextRepo
) -> None:
    await _seed(audio_repo, stt_repo, texts=["采购流程需要两周"], start=BASE + timedelta(hours=2))
    await _seed(audio_repo, stt_repo, texts=["采购流程两周能走完"], start=BASE)
    service = _service(stt_repo)

    hits = await service.search(user_id=1, query="采购流程")

    assert len(hits) == 2
    # 最相关的必须在最前；时间顺序由调用方自己排
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


async def test_recent_items_win_on_equal_similarity(
    audio_repo: InMemoryAudioSourceRepo, stt_repo: InMemorySttTextRepo
) -> None:
    text = "预算大概是三十万"
    await _seed(audio_repo, stt_repo, texts=[text], start=BASE - timedelta(days=200))
    await _seed(audio_repo, stt_repo, texts=[text], start=BASE - timedelta(days=1))
    service = _service(stt_repo, now=BASE)

    hits = await service.search(user_id=1, query=text, top_k=1)

    assert len(hits) == 1
    assert hits[0].item.absolute_start == BASE - timedelta(days=1)


async def test_time_range_filter(
    audio_repo: InMemoryAudioSourceRepo, stt_repo: InMemorySttTextRepo
) -> None:
    await _seed(audio_repo, stt_repo, texts=["预算三十万"], start=BASE - timedelta(days=10))
    await _seed(audio_repo, stt_repo, texts=["预算三十万"], start=BASE)
    service = _service(stt_repo, now=BASE)

    hits = await service.search(user_id=1, query="预算", from_=BASE - timedelta(days=1))

    assert len(hits) == 1
    assert hits[0].item.absolute_start == BASE


async def test_speaker_filter_excludes_unmarked_items(
    audio_repo: InMemoryAudioSourceRepo, stt_repo: InMemorySttTextRepo
) -> None:
    await _seed(audio_repo, stt_repo, texts=["预算三十万"])
    service = _service(stt_repo)

    # 数据里 speaker_id 都是 None，按 speakerIds=[1] 过滤应当全部滤掉
    assert await service.search(user_id=1, query="预算", speaker_ids=[1]) == []


async def test_index_does_not_leak_across_users(
    audio_repo: InMemoryAudioSourceRepo, stt_repo: InMemorySttTextRepo
) -> None:
    await _seed(audio_repo, stt_repo, texts=["预算三十万"], user_id=1)
    service = _service(stt_repo)

    assert await service.search(user_id=2, query="预算") == []


async def test_stale_index_entries_are_skipped(
    audio_repo: InMemoryAudioSourceRepo, stt_repo: InMemorySttTextRepo
) -> None:
    audio_id = await _seed(audio_repo, stt_repo, texts=["预算三十万"])
    service = _service(stt_repo)
    await service.reindex(user_id=1)

    # 模拟索引领先于 RDB：转写被重算成空，但向量还没清
    await stt_repo.replace_for_audio(user_id=1, audio_source_id=audio_id, rows=[])

    assert await service.search(user_id=1, query="预算") == []


async def test_invalidate_forces_rebuild(
    audio_repo: InMemoryAudioSourceRepo, stt_repo: InMemorySttTextRepo
) -> None:
    await _seed(audio_repo, stt_repo, texts=["预算三十万"])
    service = _service(stt_repo)
    assert len(await service.search(user_id=1, query="预算")) == 1

    # 新转写落地后 worker 会 invalidate；不重建的话新内容永远搜不到
    await _seed(audio_repo, stt_repo, texts=["预算改成了五十万"], start=BASE + timedelta(hours=1))
    assert len(await service.search(user_id=1, query="预算")) == 1

    service.invalidate(user_id=1)
    assert len(await service.search(user_id=1, query="预算")) == 2


@pytest.fixture
def search_resources(resources: Resources, stt_repo: InMemorySttTextRepo) -> Resources:
    resources.search = _service(stt_repo)
    return resources


@pytest.fixture
async def search_client(
    settings: Settings, search_resources: Resources
) -> AsyncIterator[AsyncClient]:
    app = create_app(settings, resources=search_resources)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client


async def test_search_endpoint_returns_hits_with_offsets(
    search_client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
) -> None:
    await _seed(audio_repo, stt_repo, texts=["预算我这边初步估了三十万左右", "采购流程需要两周"])

    response = await search_client.post(
        "/v1/search", headers=auth_headers, json={"query": "预算多少", "topK": 1}
    )

    assert response.status_code == 200, response.text
    items = response.json()["items"]
    assert len(items) == 1
    assert "预算" in items[0]["text"]
    # 偏移必须能直接喂给 playback，否则检索结果无法核对
    assert items[0]["audioStartOffset"] == 0
    assert items[0]["audioEndOffset"] == 900
    assert items[0]["score"] > 0
    assert items[0]["audioSourceId"] >= 1
    assert items[0]["absoluteStartDateTime"].startswith("2026-11-23T01:00:00")


async def test_search_endpoint_requires_token(search_client: AsyncClient) -> None:
    response = await search_client.post("/v1/search", json={"query": "预算"})

    assert response.status_code == 401


async def test_search_endpoint_rejects_empty_query(
    search_client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    response = await search_client.post("/v1/search", headers=auth_headers, json={"query": ""})

    assert response.status_code == 422
    assert response.headers["content-type"].startswith("application/problem+json")


async def test_search_endpoint_rejects_inverted_range(
    search_client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    response = await search_client.post(
        "/v1/search",
        headers=auth_headers,
        json={
            "query": "预算",
            "from": "2026-11-24T00:00:00Z",
            "to": "2026-11-23T00:00:00Z",
        },
    )

    assert response.status_code == 400


async def test_search_returns_501_when_service_missing(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    response = await client.post("/v1/search", headers=auth_headers, json={"query": "预算"})

    assert response.status_code == 501
    assert response.json()["title"] == "检索未启用"


async def test_time_intent_filters_by_parsed_range(
    search_client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
) -> None:
    # 一条 200 天前、一条今天；问「今天」只能命中后者
    await _seed(
        audio_repo, stt_repo, texts=["预算三十万"], start=datetime.now(UTC) - timedelta(days=200)
    )
    # 不能写 now - 5min：用户时区刚过零点的那 5 分钟里它会落到「昨天」，
    # 而「今天」的区间从今天 00:00 起，于是这条数据被过滤掉、测试莫名失败。
    # 取用户时区当天的固定时刻，任何时间跑都落在「今天」范围内。
    zone = ZoneInfo("Asia/Shanghai")
    local_midnight = datetime.now(zone).replace(hour=0, minute=0, second=0, microsecond=0)
    today_start = (local_midnight + timedelta(seconds=1)).astimezone(UTC)
    await _seed(audio_repo, stt_repo, texts=["预算五十万"], start=today_start)

    response = await search_client.post(
        "/v1/search", headers=auth_headers, json={"query": "今天的预算", "topK": 5}
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert [item["text"] for item in body["items"]] == ["预算五十万"]
    assert body["appliedRange"]["label"] == "今天"

    # 区间边界必须落在用户时区的自然日上（测试用 Asia/Shanghai），不是 UTC 日
    zone = ZoneInfo("Asia/Shanghai")
    start = datetime.fromisoformat(body["appliedRange"]["rangeStart"].replace("Z", "+00:00"))
    end = datetime.fromisoformat(body["appliedRange"]["rangeEnd"].replace("Z", "+00:00"))
    assert start.astimezone(zone).date() == datetime.now(zone).date()
    assert (end - start) == timedelta(days=1)
    assert start.hour == 16 or start.hour == 0  # 北京 00:00 == UTC 16:00 前一天


async def test_explicit_range_is_reported_as_request_specified(
    search_client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
) -> None:
    await _seed(audio_repo, stt_repo, texts=["预算三十万"], start=BASE)

    response = await search_client.post(
        "/v1/search",
        headers=auth_headers,
        json={
            "query": "预算",
            "from": "2026-11-01T00:00:00Z",
            "to": "2026-12-01T00:00:00Z",
            "topK": 3,
        },
    )

    body = response.json()
    assert body["appliedRange"]["label"] == "请求指定"
    assert body["appliedRange"]["rangeStart"].startswith("2026-11-01")
    assert len(body["items"]) == 1


async def test_no_time_expression_leaves_range_null(
    search_client: AsyncClient,
    auth_headers: dict[str, str],
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
) -> None:
    await _seed(audio_repo, stt_repo, texts=["预算三十万"], start=BASE)

    response = await search_client.post(
        "/v1/search", headers=auth_headers, json={"query": "预算多少钱", "topK": 3}
    )

    body = response.json()
    assert body["appliedRange"] is None
    assert len(body["items"]) == 1

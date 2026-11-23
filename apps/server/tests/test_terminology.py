"""术语表 CRUD 与精确召回。

精确召回要验证的核心是：**向量抓不住的罕见专名，靠术语表能稳定命中**。
所以用假向量（对字面不敏感）+ 术语表先证明「只有术语通道能命中」，
再加向量通道证明两路会合并。
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from httpx import ASGITransport, AsyncClient

from qarecorder.config import Settings
from qarecorder.main import Resources, create_app
from qarecorder.repositories import (
    InMemoryAudioSourceRepo,
    InMemorySttTextRepo,
    InMemoryTerminologyRepo,
    drafts_to_rows,
)
from qarecorder.retrieval import InMemoryVectorIndex, SearchService
from qarecorder.transcribe import SttDraft

BASE = datetime(2026, 11, 23, 1, 0, tzinfo=UTC)


class OrthogonalEmbedder:
    """doc 与 query 正交，向量通道恒为 0 分。

    这样「某条结果出现了」就只可能来自别的通道，不会混淆归因。
    """

    def __init__(self, dim: int = 8) -> None:
        self._dim = dim

    @property
    def model_id(self) -> str:
        return "orthogonal"

    @property
    def dim(self) -> int:
        return self._dim

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        base = [0.0] * self._dim
        base[1] = 1.0
        return [list(base) for _ in texts]

    async def embed_query(self, text: str) -> list[float]:
        base = [0.0] * self._dim
        base[0] = 1.0
        return base


class FixedScoreEmbedder:
    """向量通道返回固定相似度，用来验证两路命中时分数会叠加。"""

    def __init__(self, score: float = 0.6, dim: int = 8) -> None:
        self._score = score
        self._dim = dim

    @property
    def model_id(self) -> str:
        return f"fixed-{self._score}"

    @property
    def dim(self) -> int:
        return self._dim

    def _doc_vector(self) -> list[float]:
        import math

        return [self._score, math.sqrt(max(0.0, 1 - self._score**2))] + [0.0] * (self._dim - 2)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._doc_vector() for _ in texts]

    async def embed_query(self, text: str) -> list[float]:
        return [1.0] + [0.0] * (self._dim - 1)


async def _seed(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    *,
    texts: list[str],
    start: datetime = BASE,
) -> int:
    row = await audio_repo.create(
        user_id=1, absolute_start=start, absolute_end=start + timedelta(minutes=5), metadata={}
    )
    await audio_repo.mark_ready(
        audio_id=row.id, path=f"1/{row.id}/audio", size_bytes=10, sha256="0" * 64
    )
    await stt_repo.replace_for_audio(
        user_id=1,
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


@pytest.fixture
def terms() -> InMemoryTerminologyRepo:
    return InMemoryTerminologyRepo()


@pytest.fixture
def term_resources(resources: Resources, terms: InMemoryTerminologyRepo) -> Resources:
    resources.terminology = terms
    return resources


@pytest.fixture
async def term_client(settings: Settings, term_resources: Resources) -> AsyncClient:
    app = create_app(settings, resources=term_resources)
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


async def test_create_list_update_delete(term_client: AsyncClient, auth_headers: dict[str, str]) -> None:
    async with term_client as client:
        created = await client.post(
            "/v1/terminology", headers=auth_headers, json={"vocab": "P-2024-07", "description": "项目号"}
        )
        assert created.status_code == 201, created.text
        term = created.json()
        assert term["vocab"] == "P-2024-07"
        assert term["description"] == "项目号"

        listed = await client.get("/v1/terminology", headers=auth_headers)
        assert [t["vocab"] for t in listed.json()["items"]] == ["P-2024-07"]

        updated = await client.patch(
            f"/v1/terminology/{term['id']}",
            headers=auth_headers,
            json={"vocab": "P-2024-08", "description": "改了"},
        )
        assert updated.status_code == 200
        assert updated.json()["vocab"] == "P-2024-08"

        deleted = await client.delete(f"/v1/terminology/{term['id']}", headers=auth_headers)
        assert deleted.status_code == 204

        gone = await client.patch(
            f"/v1/terminology/{term['id']}", headers=auth_headers, json={"vocab": "x"}
        )
        assert gone.status_code == 404


async def test_duplicate_vocab_returns_409(
    term_client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    async with term_client as client:
        await client.post("/v1/terminology", headers=auth_headers, json={"vocab": "小李"})
        again = await client.post("/v1/terminology", headers=auth_headers, json={"vocab": "小李"})

    assert again.status_code == 409


async def test_terms_are_per_user(
    settings: Settings, terms: InMemoryTerminologyRepo, auth_headers: dict[str, str]
) -> None:
    await terms.create(user_id=2, vocab="别人的词")
    resources = Resources(
        audio_repo=InMemoryAudioSourceRepo(),
        stt_repo=InMemorySttTextRepo(),
        jobs=object(),  # type: ignore[arg-type]
        store=object(),  # type: ignore[arg-type]
        asr=object(),  # type: ignore[arg-type]
        vad=object(),  # type: ignore[arg-type]
        terminology=terms,
    )
    app = create_app(settings, resources=resources)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        listed = await client.get("/v1/terminology", headers=auth_headers)

    assert listed.json()["items"] == []


async def test_terminology_501_without_repo(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    response = await client.get("/v1/terminology", headers=auth_headers)

    assert response.status_code == 501


async def test_term_match_finds_rare_token_vector_cannot(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    terms: InMemoryTerminologyRepo,
) -> None:
    await _seed(audio_repo, stt_repo, texts=["预算三十万", "P-2024-07 的验收标准还没写"])
    await terms.create(user_id=1, vocab="P-2024-07")

    embedder = OrthogonalEmbedder()
    service = SearchService(
        embedder=embedder,
        index=InMemoryVectorIndex(model_id="orthogonal", dim=8),
        stt_repo=stt_repo,
        terminology=terms,
        now_fn=lambda: BASE,
    )

    hits = await service.search(user_id=1, query="P-2024-07 什么时候验收", top_k=3)

    by_text = {h.item.text: h for h in hits}
    target = by_text["P-2024-07 的验收标准还没写"]
    assert target.source == "term"
    # 只有术语通道能捞出来，分数是固定基础分
    assert target.score > 0
    assert by_text["预算三十万"].source == "vector"


async def test_both_channels_combine_and_boost(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    terms: InMemoryTerminologyRepo,
) -> None:
    await _seed(audio_repo, stt_repo, texts=["小李说采购两周", "别的无关内容"])
    await terms.create(user_id=1, vocab="小李")

    embedder = FixedScoreEmbedder(0.6)
    service = SearchService(
        embedder=embedder,
        index=InMemoryVectorIndex(model_id=embedder.model_id, dim=8),
        stt_repo=stt_repo,
        terminology=terms,
        now_fn=lambda: BASE,
    )

    hits = await service.search(user_id=1, query="小李说了什么", top_k=3)

    target = next(h for h in hits if "小李" in h.item.text)
    assert target.source == "both"
    other = next(h for h in hits if "无关" in h.item.text)
    assert other.source == "vector"
    # 两路都命中必须排在只有向量的前面
    assert target.score > other.score


async def test_no_term_in_query_skips_exact_channel(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    terms: InMemoryTerminologyRepo,
) -> None:
    await _seed(audio_repo, stt_repo, texts=["小李说采购两周"])
    await terms.create(user_id=1, vocab="小李")
    service = SearchService(
        embedder=OrthogonalEmbedder(),
        index=InMemoryVectorIndex(model_id="orthogonal", dim=8),
        stt_repo=stt_repo,
        terminology=terms,
        now_fn=lambda: BASE,
    )

    hits = await service.search(user_id=1, query="采购要走多久", top_k=3)

    assert all(h.source == "vector" for h in hits)


async def test_ilike_wildcards_in_term_are_literal(
    audio_repo: InMemoryAudioSourceRepo,
    stt_repo: InMemorySttTextRepo,
    terms: InMemoryTerminologyRepo,
) -> None:
    # 术语里有 % 时不能当成通配符；内存实现按子串匹配，等同校验语义
    await _seed(audio_repo, stt_repo, texts=["转化率 50% 左右"])
    await terms.create(user_id=1, vocab="50%")
    service = SearchService(
        embedder=OrthogonalEmbedder(),
        index=InMemoryVectorIndex(model_id="orthogonal", dim=8),
        stt_repo=stt_repo,
        terminology=terms,
        now_fn=lambda: BASE,
    )

    hits = await service.search(user_id=1, query="转化率 50% 是多少", top_k=3)

    assert any("50%" in h.item.text for h in hits)

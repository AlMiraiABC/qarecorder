"""检索链路。

当前实现的通道：

    问题 → 向量召回 → 时间衰减 → 过滤 → top K → 按时间升序

设计里的图召回（Neo4j）、精确召回（术语库）、cross-encoder 重排都还没实现，
见 docs/server/knowledgebase.md「查询」。少了这些通道不影响链路成立：向量召回
本身就是主通道，其余是提高命中率的增强。

**没有 LLM 也能检索，但不能生成**：本模块只返回片段列表，这是知识库文档里写明的
降级路径（「放弃生成，改为返回检索到的片段列表」）。生成层需要接模型，且有
「引用强制」校验，属于 M6。
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from qarecorder.repositories.stt_text import SttTextRepo, TranscriptItem
from qarecorder.repositories.terminology import TerminologyRepo

from .embedding import Embedder
from .reranker import Reranker
from .vectors import VectorIndex


@dataclass(frozen=True)
class SearchHit:
    item: TranscriptItem
    score: float
    # 该片段是被哪条通道捞出来的：vector / term / both
    source: str = "vector"


class SearchService:
    def __init__(
        self,
        *,
        embedder: Embedder,
        index: VectorIndex,
        stt_repo: SttTextRepo,
        terminology: TerminologyRepo | None = None,
        decay_alpha: float = 0.3,
        decay_tau_days: float = 30.0,
        candidate_limit: int = 100,
        max_index_items: int = 50_000,
        exact_bonus: float = 0.15,
        exact_only_score: float = 0.55,
        reranker: Reranker | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        if embedder.model_id != index.model_id or embedder.dim != index.dim:
            raise ValueError("Embedding model identity/dimension does not match vector index")
        self._embedder = embedder
        self._index = index
        self._stt_repo = stt_repo
        self._terminology = terminology
        self._alpha = decay_alpha
        self._tau_days = decay_tau_days
        self._candidate_limit = candidate_limit
        self._max_index_items = max_index_items
        self._exact_bonus = exact_bonus
        self._exact_only_score = exact_only_score
        self._reranker = reranker
        self._now = now_fn or (lambda: datetime.now(UTC))
        self._indexed: set[int] = set()

    @property
    def embedder(self) -> Embedder:
        return self._embedder

    @property
    def index(self) -> VectorIndex:
        return self._index

    def invalidate(self, *, user_id: int) -> None:
        """标记索引过期。转写落地后调用，下次检索时重建。

        不做「一有变更就全量重建」：短时间内连续上传会白算多次，
        而重建的收益要等到有人真去检索时才体现。
        """
        self._indexed.discard(user_id)

    async def reindex(self, *, user_id: int) -> int:
        """从 RDB 全量重算某用户的向量。

        生产上应该由转写完成的 worker 增量写入向量库；内存索引没有持久化，
        所以这里保留全量重建作为兜底与本地开发入口。
        """
        items: list[TranscriptItem] = []
        cursor: int | None = None
        while len(items) < self._max_index_items:
            page, cursor = await self._stt_repo.list_transcripts(
                user_id=user_id, cursor=cursor, limit=200
            )
            items.extend(page)
            if cursor is None:
                break

        if not items:
            self._indexed.add(user_id)
            return 0

        vectors = await self._embedder.embed_documents([item.text for item in items])
        self._index.upsert(
            user_id=user_id,
            items=[(item.id, vector) for item, vector in zip(items, vectors, strict=True)],
        )
        self._indexed.add(user_id)
        return len(items)

    async def search(
        self,
        *,
        user_id: int,
        query: str,
        from_: datetime | None = None,
        to: datetime | None = None,
        speaker_ids: list[int] | None = None,
        top_k: int = 8,
    ) -> list[SearchHit]:
        if user_id not in self._indexed:
            await self.reindex(user_id=user_id)

        query_vector = await self._embedder.embed_query(query)
        candidates = self._index.search(
            user_id=user_id, vector=query_vector, limit=max(self._candidate_limit, top_k)
        )
        vector_scores = {c.stt_id: c.score for c in candidates}
        exact_items = await self._term_matches(user_id=user_id, query=query)
        exact_ids = {item.id for item in exact_items}

        candidate_ids = list(vector_scores) + [i for i in exact_ids if i not in vector_scores]
        if not candidate_ids:
            return []

        by_id = {
            item.id: item
            for item in await self._stt_repo.list_by_ids(
                user_id=user_id, stt_ids=candidate_ids
            )
        }

        now = self._now()
        scored: list[SearchHit] = []
        for stt_id in candidate_ids:
            item = by_id.get(stt_id)
            # 索引与 RDB 短暂不一致时（删了还没清除索引）跳过而不是报错
            if item is None:
                continue
            if from_ is not None and item.absolute_start < from_:
                continue
            if to is not None and item.absolute_start >= to:
                continue
            if speaker_ids is not None and item.speaker_id not in speaker_ids:
                continue

            vector_score = vector_scores.get(stt_id, 0.0)
            if stt_id in exact_ids:
                # 术语命中本身就是很强的信号，但不能凭空盖过语义高度匹配的片段
                score = min(1.0, vector_score + self._exact_bonus) if vector_score else self._exact_only_score
                source = "both" if vector_score else "term"
            else:
                score = vector_score
                source = "vector"
            scored.append(
                SearchHit(item=item, score=score * self._decay(item, now), source=source)
            )

        scored.sort(key=lambda hit: hit.score, reverse=True)
        scored = scored[: max(self._candidate_limit, top_k)]

        if self._reranker is not None and scored:
            rerank_scores = self._reranker.rerank(
                query=query,
                texts=[hit.item.text for hit in scored],
            )
            if len(rerank_scores) != len(scored):
                raise ValueError("reranker 返回分数数量与候选片段数量不一致")
            scored = [
                SearchHit(
                    item=hit.item,
                    score=hit.score * 0.7 + rerank_score * 0.3,
                    source=hit.source,
                )
                for hit, rerank_score in zip(scored, rerank_scores, strict=True)
            ]
            scored.sort(key=lambda hit: hit.score, reverse=True)
        # 按相关度降序返回：检索接口的第一职责是「最相关的排最前」。
        # 设计文档里「按时间升序」是给 LLM 组上下文的顺序，那是生成层的事，
        # 直接套到检索响应上会让用户看到的第一条与问题无关。
        return scored[:top_k]

    def _decay(self, item: TranscriptItem, now: datetime) -> float:
        age_days = max(0.0, (now - item.absolute_start).total_seconds() / 86400.0)
        return self._alpha + (1.0 - self._alpha) * math.exp(-age_days / self._tau_days)

    async def _term_matches(self, *, user_id: int, query: str) -> list[TranscriptItem]:
        """术语精确召回。

        没有分词器，所以只认用户自己维护的术语表——把问句里出现的术语当关键词去
        字面匹配。这样「小李」「P-2024-07」这类向量模型抓不住的词能稳定命中，
        而不会因为乱切词引入大量假阳性。
        """
        if self._terminology is None:
            return []
        terms = await self._terminology.list(user_id=user_id)
        hit_terms = [t.vocab for t in terms if t.vocab and t.vocab in query]
        if not hit_terms:
            return []
        return await self._stt_repo.search_text(
            user_id=user_id, keywords=hit_terms, limit=self._candidate_limit
        )

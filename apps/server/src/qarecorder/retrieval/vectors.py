"""向量索引。

内存实现的目的是在没有任何服务和外部依赖的情况下跑通检索链路；生产实现是 Qdrant
的 `stt-text` 集合（见 docs/server/knowledgebase.md），两者接口一致。

索引只存 `stt_id → 向量`，不存文本：PATCH 改字后要立刻反映在检索结果里，而向量可以
暂时是旧的（模型版本策略见 knowledgebase.md）。回表拿文本比同步维护两份副本更不容易出错。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, cast
from uuid import UUID

import numpy as np


@dataclass(frozen=True)
class ScoredId:
    stt_id: int
    score: float


class VectorIndex(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def upsert(self, *, user_id: int, items: list[tuple[int, list[float]]]) -> None: ...

    def search(self, *, user_id: int, vector: list[float], limit: int) -> list[ScoredId]: ...

    def delete(self, *, user_id: int, stt_ids: list[int]) -> None: ...

    def count(self, *, user_id: int) -> int: ...


class InMemoryVectorIndex:
    def __init__(self, *, model_id: str, dim: int) -> None:
        self._model_id = model_id
        self._dim = dim
        self._rows: dict[int, dict[int, np.ndarray]] = {}
        # 检索时把该用户的向量摊成矩阵，改动即失效
        self._matrix: dict[int, tuple[list[int], np.ndarray]] = {}

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dim(self) -> int:
        return self._dim

    def upsert(self, *, user_id: int, items: list[tuple[int, list[float]]]) -> None:
        rows = self._rows.setdefault(user_id, {})
        for stt_id, vector in items:
            if len(vector) != self._dim:
                raise ValueError(f"向量维度 {len(vector)} 与索引维度 {self._dim} 不一致")
            rows[stt_id] = _normalize(np.asarray(vector, dtype=np.float32))
        self._matrix.pop(user_id, None)

    def delete(self, *, user_id: int, stt_ids: list[int]) -> None:
        rows = self._rows.get(user_id)
        if not rows:
            return
        for stt_id in stt_ids:
            rows.pop(stt_id, None)
        self._matrix.pop(user_id, None)

    def count(self, *, user_id: int) -> int:
        return len(self._rows.get(user_id, {}))

    def search(self, *, user_id: int, vector: list[float], limit: int) -> list[ScoredId]:
        ids, matrix = self._snapshot(user_id)
        if not ids:
            return []

        query = _normalize(np.asarray(vector, dtype=np.float32))
        if query.shape[0] != matrix.shape[1]:
            raise ValueError(f"查询向量维度 {query.shape[0]} 与索引维度 {matrix.shape[1]} 不一致")

        scores = matrix @ query
        order = np.argsort(-scores, kind="stable")[:limit]
        return [ScoredId(stt_id=ids[int(i)], score=float(scores[int(i)])) for i in order]

    def _snapshot(self, user_id: int) -> tuple[list[int], np.ndarray]:
        cached = self._matrix.get(user_id)
        if cached is not None:
            return cached

        rows = self._rows.get(user_id, {})
        ids = list(rows)
        matrix = (
            np.stack([rows[i] for i in ids])
            if ids
            else np.zeros((0, self._dim), dtype=np.float32)
        )
        self._matrix[user_id] = (ids, matrix)
        return ids, matrix


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return vector
    return vector / norm


class QdrantVectorIndex:
    """Qdrant 实现的向量索引。

    点只保存 STTId 与过滤 payload，不保存正文；正文仍从 PostgreSQL 回表，
    这样改文本和删除时不会维护两份副本。
    """

    def __init__(
        self,
        *,
        url: str,
        model_id: str,
        dim: int,
        collection_name: str = "stt-text",
        timeout: int = 5,
    ) -> None:
        self._url = url
        self._model_id = model_id
        self._dim = dim
        self._collection_name = collection_name
        self._timeout = timeout
        self._client: Any
        self._ensure_client()

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dim(self) -> int:
        return self._dim

    def _ensure_client(self) -> object:
        if hasattr(self, "_client"):
            return self._client
        from qdrant_client import QdrantClient

        self._client = QdrantClient(url=self._url, timeout=self._timeout)
        return self._client

    def upsert(self, *, user_id: int, items: list[tuple[int, list[float]]]) -> None:
        from qdrant_client.models import PointStruct

        if not items:
            return
        points: list[PointStruct] = []
        for stt_id, vector in items:
            if len(vector) != self._dim:
                raise ValueError(f"向量维度 {len(vector)} 与索引维度 {self._dim} 不一致")
            points.append(
                PointStruct(
                    id=stt_id,
                    vector=_normalize(np.asarray(vector, dtype=np.float32)).tolist(),
                    payload={
                        "User": user_id,
                        "STTId": stt_id,
                        "ModelId": self._model_id,
                    },
                )
            )
        self._ensure_client().upsert(  # type: ignore[attr-defined]
            collection_name=self._collection_name,
            points=points,
            wait=True,
        )

    def search(self, *, user_id: int, vector: list[float], limit: int) -> list[ScoredId]:
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        if len(vector) != self._dim:
            raise ValueError(f"查询向量维度 {len(vector)} 与索引维度 {self._dim} 不一致")
        response = self._ensure_client().query_points(  # type: ignore[attr-defined]
            collection_name=self._collection_name,
            query=_normalize(np.asarray(vector, dtype=np.float32)).tolist(),
            query_filter=Filter(
                must=[
                    FieldCondition(key="User", match=MatchValue(value=user_id)),
                    FieldCondition(key="ModelId", match=MatchValue(value=self._model_id)),
                ]
            ),
            limit=limit,
            with_payload=True,
        )
        return [
            ScoredId(stt_id=int(point.payload["STTId"]), score=float(point.score))
            for point in response.points
            if point.payload and "STTId" in point.payload
        ]

    def delete(self, *, user_id: int, stt_ids: list[int]) -> None:
        if not stt_ids:
            return
        from qdrant_client.models import PointIdsList

        self._ensure_client().delete(  # type: ignore[attr-defined]
            collection_name=self._collection_name,
            points_selector=PointIdsList(
                points=cast(list[int | str | UUID], stt_ids)
            ),
            wait=True,
        )

    def count(self, *, user_id: int) -> int:
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        result = self._ensure_client().count(  # type: ignore[attr-defined]
            collection_name=self._collection_name,
            count_filter=Filter(
                must=[
                    FieldCondition(key="User", match=MatchValue(value=user_id)),
                    FieldCondition(key="ModelId", match=MatchValue(value=self._model_id)),
                ]
            ),
            exact=True,
        )
        return int(result.count)

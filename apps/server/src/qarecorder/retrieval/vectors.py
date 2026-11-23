"""向量索引。

内存实现的目的是在没有任何服务和外部依赖的情况下跑通检索链路；生产实现是 Qdrant
的 `stt-text` 集合（见 docs/server/knowledgebase.md），两者接口一致。

索引只存 `stt_id → 向量`，不存文本：PATCH 改字后要立刻反映在检索结果里，而向量可以
暂时是旧的（模型版本策略见 knowledgebase.md）。回表拿文本比同步维护两份副本更不容易出错。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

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

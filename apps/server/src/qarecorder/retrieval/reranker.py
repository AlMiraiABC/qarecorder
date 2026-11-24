"""检索重排接口。

生产可替换为 cross-encoder；本地轻量实现只做字符重叠打分，接口保持一致，
因此接入真实 reranker 时不需要改检索主链路。
"""

from __future__ import annotations

import re
from typing import Protocol


class Reranker(Protocol):
    def rerank(self, *, query: str, texts: list[str]) -> list[float]: ...


class LexicalReranker:
    """无外部模型的确定性重排，用于本地入口和 reranker 降级。"""

    def rerank(self, *, query: str, texts: list[str]) -> list[float]:
        query_terms = _terms(query)
        if not query_terms:
            return [0.0] * len(texts)
        scores: list[float] = []
        for text in texts:
            text_terms = _terms(text)
            if not text_terms:
                scores.append(0.0)
                continue
            overlap = len(query_terms & text_terms)
            scores.append(overlap / len(query_terms | text_terms))
        return scores


def _terms(text: str) -> set[str]:
    normalized = re.sub(r"[^\w\u4e00-\u9fff]+", " ", text.lower())
    chars = [char for char in normalized if not char.isspace()]
    if len(chars) < 2:
        return set(chars)
    return set("".join(chars[i : i + 2]) for i in range(len(chars) - 1))

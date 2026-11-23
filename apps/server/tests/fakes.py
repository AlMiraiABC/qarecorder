"""测试替身。

假向量不用真模型：真模型要下载近百兆且每次跑测试都要加载，而这里要验证的是
「排序、过滤、衰减」这些与向量本身无关的逻辑。

但也不是硬编码答案——字符 bigram 哈希是真按字面重叠算相似度，所以「预算」这种词
确实会把提到预算的句子排到前面。用它测排序是有意义的。
"""

from __future__ import annotations

import hashlib
import itertools
from collections import Counter

import numpy as np

_PUNCT = set("，。！？、；：,.!?;: \t\n「」『』（）()“”\"'")


def _bigrams(text: str) -> list[str]:
    chars = [c for c in text if c not in _PUNCT]
    if len(chars) < 2:
        return chars
    return [a + b for a, b in itertools.pairwise(chars)] + chars


class CharBigramEmbedder:
    def __init__(self, dim: int = 256) -> None:
        self._dim = dim

    @property
    def model_id(self) -> str:
        return "fake-char-bigram"

    @property
    def dim(self) -> int:
        return self._dim

    def _vector(self, text: str) -> list[float]:
        counts: Counter[int] = Counter()
        for gram in _bigrams(text):
            digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=4).digest()
            counts[int.from_bytes(digest, "big") % self._dim] += 1
        vector = np.zeros(self._dim, dtype=np.float32)
        for bucket, count in counts.items():
            vector[bucket] = float(count)
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector = vector / norm
        return [float(x) for x in vector]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

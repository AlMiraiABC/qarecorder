"""文本向量化。

模型选择见 docs/server/knowledgebase.md「已定」：生产用 bge-m3（1024 维）。本机默认用
bge-small-zh-v1.5（512 维）——两者接口一致，切换只需换 `model_id` 并重建索引。

`model_id` 会写进索引：不同模型产出的向量不可比较，混用会让排序彻底错乱且不报错，
所以索引发现 `model_id` 不匹配时必须拒绝查询而不是静默算出错误结果。
"""

from __future__ import annotations

import asyncio
from typing import Protocol


class Embedder(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def dim(self) -> int: ...

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    """onnxruntime 后端，不需要 torch。

    模型首次使用会从 HuggingFace 下载（bge-small-zh-v1.5 约 92MB），之后走缓存。
    国内网络需设 HF_ENDPOINT=https://hf-mirror.com；完全离线时置 local_files_only。
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-zh-v1.5",
        *,
        cache_dir: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._local_files_only = local_files_only
        self._model: object | None = None
        self._dim: int | None = None

    @property
    def model_id(self) -> str:
        return self._model_name

    @property
    def dim(self) -> int:
        return self._ensure_dim()

    def _ensure_model(self) -> object:
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(
                self._model_name,
                cache_dir=self._cache_dir or _hf_hub_cache(),
                local_files_only=self._local_files_only,
            )
        return self._model

    def _ensure_dim(self) -> int:
        if self._dim is None:
            model = self._ensure_model()
            self._dim = int(model.embedding_size)  # type: ignore[attr-defined]
        return self._dim

    def _embed(self, texts: list[str]) -> list[list[float]]:
        model = self._ensure_model()
        return [[float(x) for x in vec] for vec in model.embed(texts)]  # type: ignore[attr-defined]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return await asyncio.to_thread(self._embed, texts)

    async def embed_query(self, text: str) -> list[float]:
        vectors = await asyncio.to_thread(self._embed, [text])
        return vectors[0]


def _hf_hub_cache() -> str | None:
    """复用 HuggingFace 的模型缓存目录。

    fastembed 默认把模型放在 %TEMP%/fastembed_cache，与 huggingface_hub 的缓存互不相通：
    同一个模型会下两遍。指向 HF 缓存后，`hf download`/`snapshot_download` 下过的模型
    可以直接复用，也便于离线环境预置。
    """
    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        return str(HF_HUB_CACHE)
    except Exception:
        return None

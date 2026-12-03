"""Local-only, explicitly configured ONNX text embeddings; no model discovery/downloads."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

if TYPE_CHECKING:
    from ..config import Settings


class Embedder(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def dim(self) -> int: ...

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class OnnxEmbedder:
    """Accept only integer token inputs and an explicit pooled/token output contract.

    model_name must identify an immutable artifact revision (including external ONNX
    weights). The index identity also fingerprints the graph, tokenizer and contract.
    CPU is fixed independently of ASR execution-provider settings.
    """

    def __init__(
        self,
        model_name: str,
        *,
        model_path: str,
        tokenizer_path: str,
        dim: int,
        output_name: str,
        pooling: str,
        normalize: bool,
        max_length: int,
        pad_id: int,
        pad_token: str,
        add_special_tokens: bool,
        query_prefix: str = "",
        batch_size: int = 32,
    ) -> None:
        if not model_name.strip() or not output_name.strip():
            raise ValueError("Embedding model revision and output name must be explicit")
        if pooling not in {"cls", "mean", "pooled"}:
            raise ValueError("Embedding pooling must be cls, mean or pooled")
        if dim <= 0 or max_length <= 0 or batch_size <= 0 or pad_id < 0:
            raise ValueError("Invalid embedding dimension, length, batch size or padding id")
        self._model_path = Path(model_path)
        self._tokenizer_path = Path(tokenizer_path)
        for path in (self._model_path, self._tokenizer_path):
            if not path.is_file():
                raise ValueError(f"Embedding local file not found: {path}")
        self._dim = dim
        self._output_name = output_name
        self._pooling = pooling
        self._normalize = normalize
        self._max_length = max_length
        self._pad_id = pad_id
        self._pad_token = pad_token
        self._add_special_tokens = add_special_tokens
        self._query_prefix = query_prefix
        self._batch_size = batch_size
        contract = {
            "dim": dim, "output": output_name, "pooling": pooling,
            "normalize": normalize, "max_length": max_length, "pad_id": pad_id,
            "pad_token": pad_token, "add_special_tokens": add_special_tokens,
            "query_prefix": query_prefix, "adapter": 1,
        }
        digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode())
        for path in (self._model_path, self._tokenizer_path):
            with path.open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
        self._model_id = f"{model_name}:{digest.hexdigest()}"
        self._session: Any = None
        self._tokenizer: Any = None
        self._lock = Lock()

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dim(self) -> int:
        return self._dim

    def _load(self) -> None:
        if self._session is not None:
            return
        import onnxruntime as ort
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(self._tokenizer_path))
        if tokenizer.token_to_id(self._pad_token) != self._pad_id:
            raise ValueError("Embedding padding token/id do not match tokenizer vocabulary")
        tokenizer.enable_truncation(max_length=self._max_length)
        tokenizer.enable_padding(
            direction="right", pad_id=self._pad_id, pad_token=self._pad_token
        )
        session = ort.InferenceSession(
            str(self._model_path), providers=["CPUExecutionProvider"]
        )
        inputs = session.get_inputs()
        names = {item.name for item in inputs}
        if "input_ids" not in names or names - {
            "input_ids", "attention_mask", "token_type_ids"
        }:
            raise ValueError("Unsupported embedding ONNX inputs")
        for item in inputs:
            if item.type not in {"tensor(int64)", "tensor(int32)"} or len(item.shape) != 2:
                raise ValueError(f"Unsupported embedding input type/shape: {item.name}")
        outputs = {item.name: item for item in session.get_outputs()}
        output = outputs.get(self._output_name)
        rank = 2 if self._pooling == "pooled" else 3
        if output is None or output.type not in {
            "tensor(float)", "tensor(float16)", "tensor(double)"
        } or len(output.shape) != rank:
            raise ValueError("Embedding output name/type/rank disagrees with configured contract")
        if isinstance(output.shape[-1], int) and output.shape[-1] != self.dim:
            raise ValueError("Embedding output dimension disagrees with configured dimension")
        self._tokenizer = tokenizer
        self._session = session

    def _embed(self, texts: list[str]) -> list[list[float]]:
        # Tokenizer padding/truncation and session initialization share mutable state.
        with self._lock:
            self._load()
            result: list[list[float]] = []
            for start in range(0, len(texts), self._batch_size):
                batch = texts[start : start + self._batch_size]
                encoded = self._tokenizer.encode_batch(
                    batch, add_special_tokens=self._add_special_tokens
                )
                ids = np.asarray([item.ids for item in encoded], dtype=np.int64)
                mask = np.asarray([item.attention_mask for item in encoded], dtype=np.int64)
                types = np.asarray([item.type_ids for item in encoded], dtype=np.int64)
                if ids.ndim != 2 or ids.shape[0] != len(batch) or ids.shape[1] == 0:
                    raise ValueError("Embedding tokenizer produced an empty/invalid token batch")
                if ids.shape[1] > self._max_length or mask.shape != ids.shape or types.shape != ids.shape:
                    raise ValueError("Embedding tokenizer shapes disagree with configured contract")
                if np.any((mask != 0) & (mask != 1)) or np.any(mask.sum(axis=1) == 0):
                    raise ValueError("Embedding attention mask must contain active tokens")
                values = {"input_ids": ids, "attention_mask": mask, "token_type_ids": types}
                feeds = {}
                for item in self._session.get_inputs():
                    value = values[item.name]
                    dtype = np.int64 if item.type == "tensor(int64)" else np.int32
                    if np.any(value < 0) or np.any(value > np.iinfo(dtype).max):
                        raise ValueError(f"Embedding input outside integer range: {item.name}")
                    if any(isinstance(size, int) and size != actual
                           for size, actual in zip(item.shape, value.shape, strict=True)):
                        raise ValueError(f"Embedding input shape mismatch: {item.name}")
                    feeds[item.name] = value.astype(dtype)
                raw = np.asarray(self._session.run([self._output_name], feeds)[0])
                expected = (len(batch), self.dim) if self._pooling == "pooled" else (
                    len(batch), ids.shape[1], self.dim
                )
                if raw.shape != expected or raw.dtype.kind != "f" or not np.isfinite(raw).all():
                    raise ValueError("Embedding output shape/type/finite-value contract violated")
                vectors = raw.astype(np.float64)
                if self._pooling == "cls":
                    if np.any(mask[:, 0] != 1):
                        raise ValueError("CLS pooling requires an active first token")
                    vectors = vectors[:, 0, :]
                elif self._pooling == "mean":
                    vectors = (vectors * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1)[:, None]
                if self._normalize:
                    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
                    if not np.isfinite(norms).all() or np.any(norms == 0):
                        raise ValueError("Cannot normalize zero/non-finite embedding")
                    vectors = vectors / norms
                if not np.isfinite(vectors).all():
                    raise ValueError("Embedding pooling produced non-finite values")
                result.extend(vectors.tolist())
            return result

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return await asyncio.to_thread(self._embed, texts)

    async def embed_query(self, text: str) -> list[float]:
        return (await asyncio.to_thread(self._embed, [self._query_prefix + text]))[0]


def create_embedder(settings: Settings) -> OnnxEmbedder | None:
    if not settings.embedding_model:
        return None
    required = {
        "model_path": settings.embedding_onnx_path,
        "tokenizer_path": settings.embedding_tokenizer_path,
        "dim": settings.embedding_dim,
        "output_name": settings.embedding_output_name,
        "pooling": settings.embedding_pooling,
        "normalize": settings.embedding_normalize,
        "max_length": settings.embedding_max_length,
        "pad_id": settings.embedding_pad_id,
        "pad_token": settings.embedding_pad_token,
        "add_special_tokens": settings.embedding_add_special_tokens,
    }
    missing = [name for name, value in required.items() if value is None or value == ""]
    if missing:
        raise ValueError(f"Incomplete local embedding configuration: {', '.join(missing)}")
    return OnnxEmbedder(
        settings.embedding_model,
        **required,  # type: ignore[arg-type]
        query_prefix=settings.embedding_query_prefix,
        batch_size=settings.embedding_batch_size,
    )

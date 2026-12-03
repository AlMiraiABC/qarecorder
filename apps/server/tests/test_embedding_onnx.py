"""Explicit local embedding contracts, using fake sessions/tokenizers only."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from qarecorder.config import Settings
from qarecorder.retrieval import InMemoryVectorIndex, OnnxEmbedder, SearchService, create_embedder
from qarecorder.repositories import InMemorySttTextRepo


def _adapter(tmp_path: Path, **kwargs) -> OnnxEmbedder:
    graph = tmp_path / "model.onnx"
    tokenizer = tmp_path / "tokenizer.json"
    graph.write_bytes(b"fake graph")
    tokenizer.write_text("{}", encoding="utf-8")
    options = dict(
        model_path=str(graph), tokenizer_path=str(tokenizer), dim=2,
        output_name="chosen", pooling="mean", normalize=False,
        max_length=8, pad_id=0, pad_token="[PAD]", add_special_tokens=True,
    )
    options.update(kwargs)
    return OnnxEmbedder("local-revision-1", **options)


def _fake(adapter, output, *, input_type="tensor(int64)", input_shape=None):
    inputs = [SimpleNamespace(name=name, type=input_type, shape=input_shape or [None, None])
              for name in ("input_ids", "attention_mask", "token_type_ids")]
    adapter._session = Mock()
    adapter._session.get_inputs.return_value = inputs
    adapter._session.run.return_value = [np.asarray(output)]
    adapter._tokenizer = Mock()
    adapter._tokenizer.encode_batch.side_effect = lambda texts, **_: [
        SimpleNamespace(ids=[1, 2, 0], attention_mask=[1, 1, 0], type_ids=[0, 0, 0])
        for text in texts
    ]


def test_disabled_by_default_and_incomplete_configuration_rejected():
    assert create_embedder(Settings(_env_file=None, embedding_model="")) is None
    with pytest.raises(ValueError, match="Incomplete local embedding"):
        create_embedder(Settings(_env_file=None, embedding_model="revision"))


@pytest.mark.parametrize("pooling,expected", [
    ("mean", [[2., 3.]]), ("cls", [[1., 2.]]), ("pooled", [[3., 4.]])
])
async def test_explicit_pooling_masks_padding(tmp_path, pooling, expected):
    adapter = _adapter(tmp_path, pooling=pooling)
    output = [[3., 4.]] if pooling == "pooled" else [[[1., 2.], [3., 4.], [999., 999.]]]
    _fake(adapter, output, input_type="tensor(int32)")
    assert await adapter.embed_documents(["document"]) == expected
    feeds = adapter._session.run.call_args.args[1]
    assert feeds["input_ids"].dtype == np.int32
    assert adapter._session.run.call_args.args[0] == ["chosen"]


async def test_query_prefix_normalization_and_empty_batch(tmp_path):
    adapter = _adapter(tmp_path, pooling="pooled", normalize=True, query_prefix="query: ")
    _fake(adapter, [[3., 4.]])
    assert await adapter.embed_documents([]) == []
    assert await adapter.embed_query("text") == pytest.approx([.6, .8])
    adapter._tokenizer.encode_batch.assert_called_once_with(["query: text"], add_special_tokens=True)
    await adapter.embed_documents(["text"])
    adapter._tokenizer.encode_batch.assert_called_with(["text"], add_special_tokens=True)


@pytest.mark.parametrize("output", [
    [[1., 2.]], [[[1., 2., 3.]]], [[[float("nan"), 0.]] * 3],
    [[[float("inf"), 0.]] * 3], [[[1, 2]] * 3],
])
async def test_invalid_output_rejected(tmp_path, output):
    adapter = _adapter(tmp_path)
    _fake(adapter, output)
    with pytest.raises(ValueError, match="output shape/type/finite"):
        await adapter.embed_documents(["text"])


async def test_zero_normalization_and_static_input_mismatch_rejected(tmp_path):
    adapter = _adapter(tmp_path, pooling="pooled", normalize=True)
    _fake(adapter, [[0., 0.]])
    with pytest.raises(ValueError, match="normalize"):
        await adapter.embed_query("text")
    _fake(adapter, [[1., 2.]], input_shape=[1, 8])
    with pytest.raises(ValueError, match="input shape mismatch"):
        await adapter.embed_query("text")


def test_contract_and_tokenizer_change_identity(tmp_path):
    first = _adapter(tmp_path)
    changed = _adapter(tmp_path, query_prefix="query: ")
    assert first.model_id != changed.model_id
    (tmp_path / "tokenizer.json").write_text('{"changed": true}', encoding="utf-8")
    options = dict(model_path=str(tmp_path / "model.onnx"),
                   tokenizer_path=str(tmp_path / "tokenizer.json"), dim=2,
                   output_name="chosen", pooling="mean", normalize=False,
                   max_length=8, pad_id=0, pad_token="[PAD]", add_special_tokens=True)
    assert OnnxEmbedder("local-revision-1", **options).model_id != first.model_id
    with pytest.raises(ValueError):
        SearchService(embedder=changed,
                      index=InMemoryVectorIndex(model_id=first.model_id, dim=2),
                      stt_repo=InMemorySttTextRepo())


@pytest.mark.parametrize("input_type,output_name,output_shape", [
    ("tensor(float)", "chosen", [None, None, 2]),
    ("tensor(int64)", "wrong", [None, None, 2]),
    ("tensor(int64)", "chosen", [None, 2]),
    ("tensor(int64)", "chosen", [None, None, 3]),
])
def test_metadata_contract_rejected_without_inference(
    tmp_path, monkeypatch, input_type, output_name, output_shape
):
    import sys

    adapter = _adapter(tmp_path)
    session = Mock()
    session.get_inputs.return_value = [SimpleNamespace(
        name="input_ids", type=input_type, shape=[None, None]
    )]
    session.get_outputs.return_value = [SimpleNamespace(
        name=output_name, type="tensor(float)", shape=output_shape
    )]
    factory = Mock(return_value=session)
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=factory))
    tokenizer = Mock()
    tokenizer.token_to_id.return_value = 0
    tokenizer_class = Mock()
    tokenizer_class.from_file.return_value = tokenizer
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=tokenizer_class))
    with pytest.raises(ValueError, match="embedding|Embedding"):
        adapter._load()
    assert factory.call_args.kwargs["providers"] == ["CPUExecutionProvider"]
    session.run.assert_not_called()


async def test_bounded_batches_and_input_integer_range(tmp_path):
    adapter = _adapter(tmp_path, pooling="pooled", batch_size=1)
    _fake(adapter, [[1., 2.]])
    assert await adapter.embed_documents(["a", "b", "c"]) == [[1., 2.]] * 3
    assert adapter._session.run.call_count == 3
    adapter._tokenizer.encode_batch.side_effect = lambda texts, **_: [
        SimpleNamespace(ids=[2**32], attention_mask=[1], type_ids=[0])
    ]
    adapter._session.get_inputs.return_value = [
        SimpleNamespace(name="input_ids", type="tensor(int32)", shape=[None, None])
    ]
    with pytest.raises(ValueError, match="integer range"):
        await adapter.embed_query("text")


def test_factory_accepts_explicit_false_and_zero(tmp_path):
    _adapter(tmp_path)
    settings = Settings(
        _env_file=None, embedding_model="revision-1",
        embedding_onnx_path=str(tmp_path / "model.onnx"),
        embedding_tokenizer_path=str(tmp_path / "tokenizer.json"),
        embedding_dim=2, embedding_output_name="chosen", embedding_pooling="pooled",
        embedding_normalize=False, embedding_max_length=8,
        embedding_pad_id=0, embedding_pad_token="[PAD]", embedding_add_special_tokens=False,
    )
    assert create_embedder(settings) is not None


def test_missing_local_artifacts_rejected(tmp_path):
    with pytest.raises(ValueError, match="local file not found"):
        OnnxEmbedder(
            "revision-1", model_path=str(tmp_path / "missing.onnx"),
            tokenizer_path=str(tmp_path / "missing.json"), dim=2, output_name="chosen",
            pooling="pooled", normalize=False, max_length=8, pad_id=0,
            pad_token="[PAD]", add_special_tokens=True,
        )

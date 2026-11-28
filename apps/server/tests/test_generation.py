"""生成与引用强制。

重点验证「引用不合格时必须退化」，而不是「模型说得像不像」：前者是可执行的正确性
约束，后者只能靠人工评。
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

from qarecorder.generation import (
    Citation,
    ExtractiveGenerator,
    GenerationRequest,
    GenerationResult,
    OpenAICompatGenerator,
    fallback_answer,
    validate_citations,
)
from qarecorder.repositories import TranscriptItem
from qarecorder.retrieval import SearchHit

BASE = datetime(2026, 11, 23, 1, 0, tzinfo=UTC)


def _hit(stt_id: int, text: str) -> SearchHit:
    item = TranscriptItem(
        id=stt_id,
        audio_source_id=1,
        text=text,
        absolute_start=BASE,
        absolute_end=BASE,
        audio_start_offset=0,
        audio_end_offset=1000,
        speaker_id=None,
        speaker_label=None,
    )
    return SearchHit(item=item, score=0.9, source="vector")


def _request(*texts: str) -> GenerationRequest:
    return GenerationRequest(
        question="预算多少", hits=[_hit(i + 1, t) for i, t in enumerate(texts)]
    )


async def test_extractive_answer_cites_every_line() -> None:
    request = _request("预算三十万", "采购两周")
    result = await ExtractiveGenerator().generate(request)

    assert len(result.citations) == 2
    assert [c.transcript_id for c in result.citations] == [1, 2]
    assert "预算三十万" in result.answer
    assert "候选原话" in result.answer
    assert "尚未判断能否回答" in result.answer
    assert "[1]" in result.answer


async def test_extractive_without_hits_says_no_record() -> None:
    result = await ExtractiveGenerator().generate(GenerationRequest(question="x", hits=[]))

    assert "没有找到" in result.answer
    assert result.citations == []


def test_valid_citations_pass() -> None:
    request = _request("a", "b")
    result = GenerationResult(
        answer="答案", citations=[Citation(transcript_id=1, absolute_time=BASE)]
    )

    ok, reason = validate_citations(result, request)

    assert ok, reason


def test_citation_outside_hits_is_rejected() -> None:
    request = _request("a")
    result = GenerationResult(
        answer="答案", citations=[Citation(transcript_id=999, absolute_time=BASE)]
    )

    ok, reason = validate_citations(result, request)

    assert not ok
    assert "越界" in reason


def test_empty_citations_is_rejected() -> None:
    request = _request("a")
    result = GenerationResult(answer="听起来很确定的答案")

    ok, reason = validate_citations(result, request)

    assert not ok
    assert "没有任何引用" in reason


def test_fallback_lists_every_hit_with_citation() -> None:
    request = _request("a", "b", "c")

    result = fallback_answer(request.hits)

    assert [c.transcript_id for c in result.citations] == [1, 2, 3]
    assert "3 条原话" in result.answer


def test_openai_parser_maps_one_based_positions() -> None:
    generator = OpenAICompatGenerator(base_url="http://x", api_key="k", model="m")
    request = _request("第一句", "第二句")

    result = generator._parse('{"answer": "三十万", "citations": [2]}', request)

    assert result.answer == "三十万"
    assert [c.transcript_id for c in result.citations] == [2]
    assert result.citations[0].absolute_time == request.hits[1].item.absolute_start


def test_openai_parser_flags_unknown_position_as_out_of_range() -> None:
    generator = OpenAICompatGenerator(base_url="http://x", api_key="k", model="m")
    request = _request("第一句")

    result = generator._parse('{"answer": "编的", "citations": [7]}', request)

    # 编出来的编号保留成 -1，交给引用校验判越界，而不是悄悄丢掉
    assert [c.transcript_id for c in result.citations] == [-1]
    ok, _ = validate_citations(result, request)
    assert not ok


def test_openai_parser_handles_non_json_output() -> None:
    generator = OpenAICompatGenerator(base_url="http://x", api_key="k", model="m")
    request = _request("第一句")

    result = generator._parse("模型没按格式返回", request)

    # 没有引用，必然被校验拦下
    assert result.answer == "模型没按格式返回"
    ok, _ = validate_citations(result, request)
    assert not ok


def test_prompt_includes_every_hit() -> None:
    generator = OpenAICompatGenerator(base_url="http://x", api_key="k", model="m", max_hits=2)
    request = _request("第一句", "第二句", "第三句")

    prompt = generator._build_user_prompt(request)

    assert "1. [" in prompt and "2. [" in prompt
    assert "第三句" not in prompt


def test_payload_shape_is_json_serialisable() -> None:
    from qarecorder.generation import citations_to_payload

    payload = citations_to_payload(
        [Citation(transcript_id=3, absolute_time=BASE, speaker="A")]
    )

    assert json.loads(json.dumps(payload)) == [
        {"transcriptId": 3, "absoluteTime": BASE.isoformat(), "speaker": "A"}
    ]

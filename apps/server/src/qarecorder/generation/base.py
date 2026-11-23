"""答案生成与**引用强制**。

设计里最硬的一条：不允许出现「无引用的断言」。这里的做法是让生成器返回结构化结果
（答案 + 引用列表），再用本轮检索结果去校验：

- 引用 id 不在本轮检索结果里 → 越界，不接受
- 一条引用都没有 → 无依据，不接受
- 校验不过 → 重试一次；仍不过就**放弃生成**，退化为片段列表

退化的选择是刻意的：给一句没有出处的「答案」比给三条原话更危险——用户没法核对。

断言级校验（每句话各自带引用）需要模型严格逐句标注，当前按**整体**校验：答案至少
有一个有效引用，且所有引用都在检索结果内。这是可实现的近似，取舍记在 M6 计划里。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

from qarecorder.retrieval import SearchHit


@dataclass(frozen=True)
class Citation:
    transcript_id: int
    absolute_time: datetime
    speaker: str | None = None


@dataclass(frozen=True)
class GenerationResult:
    answer: str
    citations: list[Citation] = field(default_factory=list)


@dataclass(frozen=True)
class GenerationRequest:
    question: str
    hits: list[SearchHit]


class Generator(Protocol):
    @property
    def model_id(self) -> str: ...

    async def generate(self, request: GenerationRequest) -> GenerationResult: ...


def validate_citations(
    result: GenerationResult, request: GenerationRequest
) -> tuple[bool, str]:
    """返回 (是否合格, 不合格原因)。"""
    allowed = {hit.item.id for hit in request.hits}
    if not result.citations:
        return False, "答案没有任何引用"
    for citation in result.citations:
        if citation.transcript_id not in allowed:
            return False, f"引用越界：transcriptId {citation.transcript_id} 不在本轮检索结果内"
    return True, ""


def citations_to_payload(citations: list[Citation]) -> list[dict[str, object]]:
    return [
        {
            "transcriptId": c.transcript_id,
            "absoluteTime": c.absolute_time.isoformat(),
            "speaker": c.speaker,
        }
        for c in citations
    ]


def fallback_answer(hits: list[SearchHit]) -> GenerationResult:
    """生成失败时给什么：原话片段列表，每段都带引用。"""
    if not hits:
        return GenerationResult(answer="没有找到相关记录。")
    return GenerationResult(
        answer=f"没有生成答案，下面是检索到的 {len(hits)} 条原话。",
        citations=[Citation(transcript_id=h.item.id, absolute_time=h.item.absolute_start) for h in hits],
    )

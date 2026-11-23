"""答案生成。

没有 LLM 时用抽取式（给原话 + 引用），有 LLM 时用 OpenAI 兼容端点。两条路都必须过
引用校验，否则退化为片段列表。
"""

from .base import (
    Citation,
    GenerationRequest,
    GenerationResult,
    Generator,
    citations_to_payload,
    fallback_answer,
    validate_citations,
)
from .extractive import ExtractiveGenerator
from .openai_compat import OpenAICompatGenerator

__all__ = [
    "Citation",
    "ExtractiveGenerator",
    "GenerationRequest",
    "GenerationResult",
    "Generator",
    "OpenAICompatGenerator",
    "citations_to_payload",
    "fallback_answer",
    "validate_citations",
]

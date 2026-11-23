"""抽取式生成：不接模型也能给出**带引用的答案**。

做法是把检索到的前几条原话按相关度顺序列出来，每条标上引用编号与时间。它不是「假
答案」——每一句都能点开核对，只是不做归纳推理。

价值有两层：
1. 没有 LLM 时，`sendChatMessage` 终于能返回答案而不只是「找到 3 条记录」
2. 它是引用强制的下限参照：真模型接入后如果答案还不如这个，说明接入有问题
"""

from __future__ import annotations

from .base import Citation, GenerationRequest, GenerationResult

MAX_SENTENCES = 3


class ExtractiveGenerator:
    """按相关度取前 N 条原话拼接。"""

    def __init__(self, *, max_sentences: int = MAX_SENTENCES) -> None:
        self._max = max_sentences

    @property
    def model_id(self) -> str:
        return "extractive"

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        chosen = request.hits[: self._max]
        if not chosen:
            return GenerationResult(answer="没有找到相关记录。")

        lines: list[str] = []
        citations: list[Citation] = []
        for index, hit in enumerate(chosen, start=1):
            stamp = hit.item.absolute_start.strftime("%m-%d %H:%M")
            speaker = f"{hit.item.speaker_label}：" if hit.item.speaker_label else ""
            lines.append(f"[{index}] {stamp} {speaker}{hit.item.text}")
            citations.append(
                Citation(
                    transcript_id=hit.item.id,
                    absolute_time=hit.item.absolute_start,
                    speaker=hit.item.speaker_label,
                )
            )

        answer = "与你问的最相关的原话：\n" + "\n".join(lines)
        return GenerationResult(answer=answer, citations=citations)

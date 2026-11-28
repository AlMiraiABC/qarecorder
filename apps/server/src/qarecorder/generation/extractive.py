"""抽取式候选原话：按相关度列出片段、引用编号与时间。

向量近邻不代表片段足以回答问题，因此不宣称生成了答案；聊天接口将此模式标为降级，
用户仍可点击引用核对原文与音频。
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

        answer = "以下仅为检索到的候选原话，尚未判断能否回答你的问题；请结合引用核对：\n" + "\n".join(lines)
        return GenerationResult(answer=answer, citations=citations)

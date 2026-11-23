"""OpenAI 兼容的生成器。

用标准 `/chat/completions`，所以同一个实现能对接 OpenAI、Azure、DeepSeek、Ollama、
vLLM 等任何兼容端点——换供应商只改环境变量，不改代码。

**要求模型输出 JSON**（`{"answer": ..., "transcript_ids": [...]}`），而不是让它自由
回答后再去正文里抠引用：正文里抠出来的 id 无法验证是不是编的。拿结构化字段去比对
本轮检索结果，才谈得上「引用强制」。

未配置 `base_url` 或 `api_key` 时这个生成器不会被创建，`chat` 退回抽取式——没 key
也能跑，只是答案不具推理能力。
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from .base import Citation, GenerationRequest, GenerationResult

SYSTEM_PROMPT = (
    "你是会议录音问答助手。只能依据给定的原话片段回答，不允许编造。"
    "答案里提到的每个事实都必须来自片段，并在 citations 中给出对应编号。"
    '只输出 JSON：{"answer": "中文答案", "citations": [片段编号, ...]}。'
    "如果片段不足以回答，answer 写「没有找到相关记录」，citations 为空数组。"
)


class OpenAICompatGenerator:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 60.0,
        max_hits: int = 8,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model
        self._timeout = timeout
        self._max_hits = max_hits

    @property
    def model_id(self) -> str:
        return self._model

    def _build_user_prompt(self, request: GenerationRequest) -> str:
        lines = [f"问题：{request.question}", "", "片段："]
        for index, hit in enumerate(request.hits[: self._max_hits], start=1):
            speaker = f"{hit.item.speaker_label}：" if hit.item.speaker_label else ""
            lines.append(
                f"{index}. [{hit.item.absolute_start.isoformat()}] {speaker}{hit.item.text}"
            )
        if len(lines) == 3:
            lines.append("（无）")
        return "\n".join(lines)

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        if not request.hits:
            return GenerationResult(answer="没有找到相关记录。")

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": self._build_user_prompt(request)},
            ],
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
        }
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(
                f"{self._base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json=payload,
            )
            response.raise_for_status()
            body = response.json()

        content = body["choices"][0]["message"]["content"]
        return self._parse(content, request)

    def _parse(self, content: str, request: GenerationRequest) -> GenerationResult:
        """模型给的编号是 1-based 的片段序号，要映射回 transcriptId。

        模型复述一个不存在的编号时**不静默丢弃**，而是保留成 transcriptId=-1，
        让引用校验把它判为越界——这比悄悄吞掉更早暴露接入问题。
        """
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            return GenerationResult(answer=content.strip())

        answer = str(data.get("answer") or "").strip()
        raw_ids = data.get("citations") or []

        citations: list[Citation] = []
        for value in raw_ids:
            try:
                position = int(value)
            except (TypeError, ValueError):
                continue
            if 1 <= position <= len(request.hits):
                hit = request.hits[position - 1]
                citations.append(
                    Citation(
                        transcript_id=hit.item.id,
                        absolute_time=hit.item.absolute_start,
                        speaker=hit.item.speaker_label,
                    )
                )
            else:
                citations.append(
                    Citation(
                        transcript_id=-1,
                        absolute_time=request.hits[0].item.absolute_start,
                    )
                )
        return GenerationResult(answer=answer, citations=citations)

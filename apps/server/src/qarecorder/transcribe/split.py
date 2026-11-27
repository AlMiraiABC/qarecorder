"""词序列 → 句。

ASR 的 segment 粒度不是句级：连续语流会被合并成一大段（Spike 里 32 秒只返回 1 段）。
而 stt_text 按句存储、评测按句对齐，所以必须再切一次。

切句规则（在 Spike 里用真实语音验证过）：
1. 句末标点处切（。！？；…!?;）
2. 无标点时按停顿切，阈值 800ms
3. 逗号、顿号不切

第 3 条尤其重要：中文口语逗号极密集，按它切会把
「可以，不过得先确认预算范围」拆成两段，后续所有句子跟着错位。
"""

from __future__ import annotations

from dataclasses import dataclass

SENTENCE_END = frozenset("。！？；…!?;")
# 实测句内逗号处停顿可达 600ms，用 300~500ms 会把一句话切碎
PAUSE_SPLIT_MS = 800


@dataclass(frozen=True)
class Word:
    start_ms: int
    end_ms: int
    text: str


@dataclass(frozen=True)
class Utterance:
    start_ms: int
    end_ms: int
    text: str

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


def _ends_with_punct(text: str) -> bool:
    stripped = text.strip()
    return bool(stripped) and stripped[-1] in SENTENCE_END


def split_sentences(words: list[Word]) -> list[Utterance]:
    if not words:
        return []

    groups: list[list[Word]] = []
    current: list[Word] = []
    for idx, word in enumerate(words):
        current.append(word)
        next_gap = (
            words[idx + 1].start_ms - word.end_ms if idx + 1 < len(words) else None
        )
        long_pause = next_gap is None or next_gap >= PAUSE_SPLIT_MS
        if _ends_with_punct(word.text) or long_pause:
            groups.append(current)
            current = []
    if current:
        groups.append(current)

    out: list[Utterance] = []
    for group in groups:
        text = "".join(w.text for w in group).strip()
        if not text:
            continue
        start = max(0, group[0].start_ms)
        end = max(start, group[-1].end_ms)
        if out and out[-1].start_ms == start:
            # 强制对齐可将相邻短句映射到同一帧；合并文本，不能伪造偏移或丢句。
            previous = out[-1]
            out[-1] = Utterance(
                start_ms=start, end_ms=max(previous.end_ms, end), text=previous.text + text
            )
        else:
            out.append(Utterance(start_ms=start, end_ms=end, text=text))
    return out

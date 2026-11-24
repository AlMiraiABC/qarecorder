from __future__ import annotations

import importlib.util
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fakes import CharBigramEmbedder

from qarecorder.repositories import InMemoryAudioSourceRepo, InMemorySttTextRepo, drafts_to_rows
from qarecorder.retrieval import InMemoryVectorIndex, SearchService
from qarecorder.transcribe import SttDraft

BASE = datetime(2026, 11, 23, 1, 0, tzinfo=UTC)
DATA = Path(__file__).resolve().parents[1] / "eval" / "qa.jsonl"
SCRIPT = Path(__file__).resolve().parents[1] / "evaluate_search.py"
SPEC = importlib.util.spec_from_file_location("qarecorder_eval_search", SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("无法加载 evaluate_search.py")
eval_search = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(eval_search)


async def test_m3_eval_dataset_has_50_unique_questions() -> None:
    cases = eval_search.load_cases(DATA)

    assert len(cases) == 50
    assert len({case["question"] for case in cases}) == 50
    assert all(case["expectedText"] for case in cases)


async def test_m3_eval_reaches_recall_target_on_fixture_corpus() -> None:
    audio_repo = InMemoryAudioSourceRepo()
    stt_repo = InMemorySttTextRepo()
    cases = eval_search.load_cases(DATA)
    texts = sorted({str(case["expectedText"]) for case in cases})

    for index, text in enumerate(texts):
        start = BASE + timedelta(minutes=index)
        source = await audio_repo.create(
            user_id=1,
            absolute_start=start,
            absolute_end=start + timedelta(minutes=5),
            metadata={},
        )
        await audio_repo.mark_ready(
            audio_id=source.id,
            path=f"1/{source.id}/audio",
            size_bytes=10,
            sha256="0" * 64,
        )
        await stt_repo.replace_for_audio(
            user_id=1,
            audio_source_id=source.id,
            rows=drafts_to_rows(
                [
                    SttDraft(
                        text=text,
                        audio_start_ms=0,
                        audio_end_ms=900,
                    )
                ],
                audio_absolute_start=start,
            ),
        )

    embedder = CharBigramEmbedder()
    service = SearchService(
        embedder=embedder,
        index=InMemoryVectorIndex(model_id=embedder.model_id, dim=embedder.dim),
        stt_repo=stt_repo,
        now_fn=lambda: BASE,
    )

    hits = 0
    for case in cases:
        items = await service.search(user_id=1, query=case["question"], top_k=8)
        if any(case["expectedText"] in item.item.text for item in items):
            hits += 1

    recall = hits / len(cases)
    assert recall >= 0.90


def test_evaluate_detects_uncited_and_empty_answers(monkeypatch) -> None:
    cases = [
        {
            "question": "预算多少",
            "expectedText": "预算三十万",
            "mustNotContain": ["我没有相关记录"],
        }
    ]

    def uncited_search(_base: str, _token: str, _question: str, _top_k: int) -> dict:
        return {
            "items": [
                {
                    "text": "我没有相关记录",
                    "audioSourceId": None,
                    "audioStartOffset": None,
                    "audioEndOffset": None,
                }
            ]
        }

    monkeypatch.setattr(eval_search, "search", uncited_search)

    result = eval_search.evaluate(cases, "http://test", "token", 8)

    assert result["uncitedHitCount"] == 1
    assert result["emptyAnswerQuestions"] == ["预算多少"]
    assert result["pass"] is False

import pytest
from yamnet_context import make_context, reference_text


def test_context_only_uses_confident_audio_labels():
    context = make_context(
        [{"label": "Speech", "score": 0.8}, {"label": "Music", "score": 0.1}]
    )
    assert "Speech" in context
    assert "Music" not in context
    assert make_context([{"label": "Music", "score": 0.1}]) == ""


def test_reference_excludes_later_clips_and_uses_corrections_in_order():
    def row(start, text, clip=0):
        return {
            "originalAudio": "segmented_2.wav",
            "clipStartOffsetMs": clip,
            "clipEndOffsetMs": clip + 300000,
            "localStartMs": start,
            "localEndMs": start + 100,
            "reviewed": True,
            "correctedText": text,
            "teacherText": "not the reference",
        }

    assert (
        reference_text(
            {"rows": [row(200, "乙"), row(0, "甲"), row(0, "later", 300000)]}
        )
        == "甲乙"
    )


def test_reference_rejects_unreviewed_rows():
    with pytest.raises(ValueError):
        reference_text(
            {
                "rows": [
                    {
                        "originalAudio": "segmented_2.wav",
                        "clipStartOffsetMs": 0,
                        "clipEndOffsetMs": 300000,
                        "correctedText": "未核验",
                        "reviewed": False,
                    }
                ]
            }
        )

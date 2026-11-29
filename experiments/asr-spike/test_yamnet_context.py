"""YAMNet 上下文与参考文本的标准库单元测试。"""

import unittest

from yamnet_context import make_context, make_context_v2, reference_text


class TestYamnetContext(unittest.TestCase):
    def test_v2_context_is_concise_and_only_uses_supported_confident_events(self):
        cases = [
            ([{"label": "Speech", "score": 0.8}], "音频背景：有人说话。"),
            (
                [{"label": "Speech", "score": 0.8}, {"label": "Music", "score": 0.2}],
                "音频背景：有人说话，可能有背景音乐。",
            ),
            ([{"label": "Music", "score": 0.19}], ""),
            ([{"label": "Unknown", "score": 0.9}], ""),
        ]
        for events, expected in cases:
            with self.subTest(events=events):
                self.assertEqual(make_context_v2(events), expected)

    def test_context_only_uses_confident_audio_labels(self):
        context = make_context(
            [{"label": "Speech", "score": 0.8}, {"label": "Music", "score": 0.1}]
        )
        self.assertIn("Speech", context)
        self.assertNotIn("Music", context)
        self.assertEqual(make_context([{"label": "Music", "score": 0.1}]), "")

    def test_reference_excludes_later_clips_and_uses_corrections_in_order(self):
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

        self.assertEqual(
            reference_text(
                {"rows": [row(200, "乙"), row(0, "甲"), row(0, "later", 300000)]}
            ),
            "甲乙",
        )

    def test_reference_rejects_unreviewed_rows(self):
        with self.assertRaises(ValueError):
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


if __name__ == "__main__":
    unittest.main()

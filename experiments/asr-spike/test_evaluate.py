"""evaluate.py 的单元测试。只用标准库：

    python -m unittest discover -s experiments/asr-spike -p "test_*.py" -v
"""

from __future__ import annotations

import unittest

from evaluate import (
    edit_distance,
    evaluate,
    evaluate_transcript_text,
    match_segments,
    normalize,
    overlap_ms,
    percentile,
    transcript_from_segments,
)


def seg(start: int, end: int, text: str) -> dict:
    return {"startMs": start, "endMs": end, "text": text}


class TestNormalize(unittest.TestCase):
    def test_strips_punctuation_and_space(self):
        self.assertEqual(normalize("我们，下周 把方案定下来。"), "我们下周把方案定下来")

    def test_lowercases_latin(self):
        self.assertEqual(normalize("OK 可以"), "ok可以")

    def test_keeps_digits(self):
        self.assertEqual(normalize("预算 30 万"), "预算30万")

    def test_strips_line_breaks(self):
        self.assertEqual(normalize("我们明天\n再确认"), "我们明天再确认")


class TestEditDistance(unittest.TestCase):
    def test_identical(self):
        self.assertEqual(edit_distance("abc", "abc"), 0)

    def test_empty(self):
        self.assertEqual(edit_distance("", "abc"), 3)
        self.assertEqual(edit_distance("abc", ""), 3)

    def test_single_substitution(self):
        self.assertEqual(edit_distance("我们", "我爸"), 1)

    def test_deletion(self):
        self.assertEqual(edit_distance("我们下周", "我们下周定"), 1)

    def test_chinese_length(self):
        # 三个字全换成另外三个字，距离为 3
        self.assertEqual(edit_distance("一二三", "四五六"), 3)


class TestOverlap(unittest.TestCase):
    def test_positive_overlap(self):
        self.assertEqual(overlap_ms(seg(1000, 2000, ""), seg(1500, 2500, "")), 500)

    def test_touching_edges_is_zero(self):
        self.assertEqual(overlap_ms(seg(1000, 2000, ""), seg(2000, 3000, "")), 0)

    def test_disjoint_is_zero(self):
        self.assertEqual(overlap_ms(seg(1000, 2000, ""), seg(5000, 6000, "")), 0)


class TestMatchSegments(unittest.TestCase):
    def test_one_to_one(self):
        gold = [seg(1000, 2000, "甲"), seg(3000, 4000, "乙")]
        pred = [seg(1050, 2050, "甲"), seg(3050, 4050, "乙")]
        pairs, missed, spurious = match_segments(gold, pred)
        self.assertEqual(pairs, [(0, 0), (1, 1)])
        self.assertEqual(missed, [])
        self.assertEqual(spurious, [])

    def test_extra_prediction_is_spurious(self):
        gold = [seg(1000, 2000, "甲")]
        pred = [seg(1050, 2050, "甲"), seg(9000, 9500, "丙")]
        _, missed, spurious = match_segments(gold, pred)
        self.assertEqual(missed, [])
        self.assertEqual(spurious, [1])

    def test_missing_gold_is_missed(self):
        gold = [seg(1000, 2000, "甲"), seg(9000, 9500, "乙")]
        pred = [seg(1050, 2050, "甲")]
        _, missed, spurious = match_segments(gold, pred)
        self.assertEqual(missed, [1])
        self.assertEqual(spurious, [])

    def test_shifted_segment_not_paired(self):
        """整体错位导致无重叠时，应计为漏检 + 误检，而不是错字。"""
        gold = [seg(1000, 2000, "甲")]
        pred = [seg(5000, 6000, "甲")]
        pairs, missed, spurious = match_segments(gold, pred)
        self.assertEqual(pairs, [])
        self.assertEqual(missed, [0])
        self.assertEqual(spurious, [0])

    def test_one_pred_cannot_match_two_gold(self):
        gold = [seg(1000, 3000, "甲乙"), seg(1500, 3500, "丙丁")]
        pred = [seg(1200, 2800, "甲乙丙丁")]
        pairs, missed, _ = match_segments(gold, pred)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(len(missed), 1)


class TestMatchById(unittest.TestCase):
    """稀疏抽样时靠 id 配对，不依赖时间重叠。"""

    def test_pairs_by_id_even_when_far_apart(self):
        gold = [{"id": 7, **seg(1000, 2000, "甲")}]
        pred = [{"id": 7, **seg(9000, 9500, "甲")}]
        pairs, missed, spurious = match_segments(gold, pred)
        self.assertEqual(pairs, [(0, 0)])
        self.assertEqual(missed, [])
        self.assertEqual(spurious, [])

    def test_unannotated_predictions_are_spurious(self):
        gold = [{"id": 1, **seg(1000, 2000, "甲")}]
        pred = [
            {"id": 1, **seg(1000, 2000, "甲")},
            {"id": 2, **seg(3000, 4000, "乙")},
            {"id": 3, **seg(5000, 6000, "丙")},
        ]
        pairs, missed, spurious = match_segments(gold, pred)
        self.assertEqual(pairs, [(0, 0)])
        self.assertEqual(missed, [])
        self.assertEqual(spurious, [1, 2])

    def test_gold_id_absent_from_pred_is_missed(self):
        gold = [{"id": 1, **seg(1000, 2000, "甲")}, {"id": 99, **seg(3000, 4000, "乙")}]
        pred = [{"id": 1, **seg(1000, 2000, "甲")}]
        pairs, missed, spurious = match_segments(gold, pred)
        self.assertEqual(pairs, [(0, 0)])
        self.assertEqual(missed, [1])
        self.assertEqual(spurious, [])

    def test_falls_back_to_time_when_ids_stale(self):
        """重新转写过 id 会全变，此时必须退回时间匹配而不是判成全错。"""
        gold = [{"id": 11, "audio": "a.wav", **seg(1000, 2000, "甲")}]
        pred = [{"id": 1, **seg(1050, 2050, "甲")}]
        pairs, missed, spurious = match_segments(gold, pred)
        self.assertEqual(pairs, [(0, 0)])
        self.assertEqual(missed, [])
        self.assertEqual(spurious, [])

    def test_strategy_reported(self):
        gold = [{"id": 1, **seg(1000, 2000, "甲")}]
        pred = [{"id": 1, **seg(1000, 2000, "甲")}]
        self.assertEqual(evaluate(gold, pred)["matchStrategy"], "id")
        self.assertEqual(evaluate([seg(1000, 2000, "甲")], [seg(1000, 2000, "乙")])["matchStrategy"], "time")


class TestPercentile(unittest.TestCase):
    def test_single(self):
        self.assertEqual(percentile([120.0], 0.9), 120.0)

    def test_p90_of_ten(self):
        values = [float(i * 10) for i in range(10)]  # 0..90
        self.assertEqual(percentile(values, 0.9), 80.0)

    def test_empty_is_nan(self):
        self.assertNotEqual(percentile([], 0.9), percentile([], 0.9))  # NaN != NaN


class TestTranscriptOnly(unittest.TestCase):
    def test_text_cer_ignores_line_breaks_and_punctuation(self):
        metrics = evaluate_transcript_text("我们明天\n再确认。", "我们明天再确认")
        self.assertEqual(metrics["cer"], 0.0)
        self.assertEqual(metrics["referenceChars"], 7)

    def test_text_cer_counts_insertions_and_deletions(self):
        metrics = evaluate_transcript_text("我们明天确认", "我们明天再确认")
        self.assertEqual(metrics["editErrors"], 1)
        self.assertAlmostEqual(metrics["cer"], 1 / 6)

    def test_empty_reference_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_transcript_text("，\n", "有预测")

    def test_prediction_segments_are_joined_in_time_order(self):
        predictions = [seg(1000, 2000, "乙"), seg(0, 1000, "甲"), seg(2000, 3000, "丙")]
        self.assertEqual(transcript_from_segments(predictions), "甲乙丙")
        self.assertEqual(transcript_from_segments(predictions, (0, 2000)), "甲乙")

    def test_zero_duration_segment_is_included_at_its_time_point(self):
        prediction = [{"startMs": 12200, "endMs": 12200, "text": "乙"}]
        self.assertEqual(transcript_from_segments(prediction, (10000, 15000)), "乙")
        self.assertEqual(transcript_from_segments(prediction, (12200, 12201)), "乙")
        with self.assertRaises(ValueError):
            transcript_from_segments(prediction, (12199, 12200))

    def test_invalid_prediction_timing_is_rejected(self):
        with self.assertRaises(ValueError):
            transcript_from_segments([{"startMs": 1000, "endMs": 900, "text": "错"}])


class TestEvaluate(unittest.TestCase):
    def test_perfect_prediction(self):
        gold = [seg(1000, 2000, "我们下周定"), seg(3000, 4000, "好的")]
        pred = [seg(1000, 2000, "我们下周定"), seg(3000, 4000, "好的")]
        m = evaluate(gold, pred)
        self.assertEqual(m["cer"], 0.0)
        self.assertEqual(m["coverage"], 1.0)
        self.assertEqual(m["boundaryP90Ms"], 0.0)
        self.assertEqual(m["missed"], 0)
        self.assertEqual(m["spurious"], 0)

    def test_cer_counts_chars_not_segments(self):
        gold = [seg(1000, 2000, "12345678")]
        pred = [seg(1000, 2000, "1234")]
        m = evaluate(gold, pred)
        self.assertAlmostEqual(m["cer"], 4 / 8)

    def test_missed_segment_counted_as_full_error(self):
        """漏检的一句话整句计入错误，避免「少输出」拉低 CER。"""
        gold = [seg(1000, 2000, "1234"), seg(5000, 6000, "5678")]
        pred = [seg(1000, 2000, "1234")]
        m = evaluate(gold, pred)
        # 分母 8 字，错 4 字
        self.assertAlmostEqual(m["cer"], 4 / 8)
        self.assertEqual(m["missed"], 1)

    def test_coverage_by_characters(self):
        gold = [seg(1000, 2000, "1234"), seg(5000, 6000, "56")]
        pred = [seg(1000, 2000, "1234")]
        m = evaluate(gold, pred)
        self.assertAlmostEqual(m["coverage"], 4 / 6)

    def test_boundary_error_uses_start_offsets(self):
        gold = [seg(1000, 2000, "甲")]
        pred = [seg(1150, 2000, "甲")]
        m = evaluate(gold, pred)
        self.assertEqual(m["boundaryP90Ms"], 150.0)
        self.assertEqual(m["boundaryMaxMs"], 150.0)

    def test_spurious_only_prediction(self):
        gold = [seg(1000, 2000, "甲")]
        pred = [seg(5000, 6000, "乙")]
        m = evaluate(gold, pred)
        self.assertAlmostEqual(m["cer"], 1.0)
        self.assertEqual(m["coverage"], 0.0)
        self.assertEqual(m["spuriousRate"], 1.0)

    def test_empty_prediction(self):
        gold = [seg(1000, 2000, "甲乙")]
        m = evaluate(gold, [])
        self.assertAlmostEqual(m["cer"], 1.0)
        self.assertEqual(m["coverage"], 0.0)
        self.assertEqual(m["spurious"], 0)

    def test_split_reference_is_compared_once_in_time_order(self):
        gold = [
            {"id": 7, "sourceId": 7, "speakerLabel": "B", **seg(2000, 3000, "乙")},
            {"id": "split-7-1", "sourceId": 7, "speakerLabel": "A", **seg(1000, 2000, "甲")},
            {"id": 8, **seg(4000, 5000, "丙")},
        ]
        pred = [
            {"id": 7, **seg(1100, 3000, "甲乙")},
            {"id": 8, **seg(4000, 5000, "丙")},
        ]
        m = evaluate(gold, pred)
        self.assertEqual(m["goldSegments"], 3)
        self.assertEqual(m["goldGroups"], 2)
        self.assertEqual(m["splitGroups"], 1)
        self.assertEqual(m["matched"], 2)
        self.assertEqual(m["missed"], 0)
        self.assertEqual(m["spurious"], 0)
        self.assertEqual(m["cer"], 0.0)
        self.assertEqual(m["coverage"], 1.0)
        self.assertEqual(m["boundaryMaxMs"], 100)

    def test_split_reference_counts_missing_prediction_once(self):
        gold = [
            {"id": "split-7-1", "sourceId": 7, "speakerLabel": "A", **seg(1000, 2000, "甲")},
            {"id": 7, "sourceId": 7, "speakerLabel": "B", **seg(2000, 3000, "乙")},
        ]
        m = evaluate(gold, [])
        self.assertEqual(m["missed"], 1)
        self.assertEqual(m["cer"], 1.0)
        self.assertEqual(m["coverage"], 0.0)

    def test_split_reference_uses_time_when_prediction_ids_changed(self):
        gold = [
            {"id": "split-7-1", "sourceId": 7, "speakerLabel": "A", **seg(1000, 2000, "甲")},
            {"id": 7, "sourceId": 7, "speakerLabel": "B", **seg(2000, 3000, "乙")},
        ]
        pred = [{"id": 9, **seg(1000, 3000, "甲乙")}]
        m = evaluate(gold, pred)
        self.assertEqual(m["matchStrategy"], "time")
        self.assertEqual(m["matched"], 1)
        self.assertEqual(m["cer"], 0.0)

    def test_invalid_or_incomplete_split_is_rejected(self):
        complete = [
            {"id": "split-7-1", "sourceId": 7, "speakerLabel": "A", **seg(1000, 2000, "甲")},
            {"id": 7, "sourceId": 7, "speakerLabel": "B", **seg(2000, 3000, "乙")},
        ]
        cases = [
            complete[:1],
            [complete[0], {**complete[1], "text": ""}],
            [complete[0], {**complete[1], "speakerLabel": None}],
            [complete[0], {**complete[1], "endMs": 2000}],
            [complete[0], {**complete[1], "id": "split-7-1"}],
            complete + [{"id": 7, **seg(4000, 5000, "丙")}],
        ]
        for gold in cases:
            with self.subTest(gold=gold), self.assertRaises(ValueError):
                evaluate(gold, [])


if __name__ == "__main__":
    unittest.main()

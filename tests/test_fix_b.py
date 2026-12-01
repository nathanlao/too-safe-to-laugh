"""Unit tests for Task 2B irony-recalibration formula and evaluation."""
import unittest

import pandas as pd

from src.eval_fix_b import adjust, evaluate
from src.fix_b_scores import preprocess


class TestFixB(unittest.TestCase):
    def test_alpha_zero_is_plain_offense_score(self):
        self.assertAlmostEqual(adjust(0.8, 0.9, 0.0), 0.8)

    def test_irony_lowers_score(self):
        self.assertAlmostEqual(adjust(0.8, 1.0, 0.5), 0.4)
        self.assertAlmostEqual(adjust(0.8, 0.0, 0.5), 0.8)

    def test_subtractive_and_gated(self):
        po, pi = pd.Series([0.8, 0.8]), pd.Series([0.2, 0.9])
        self.assertEqual(adjust(po, pi, 0.5, "subtractive").round(2).tolist(), [0.7, 0.35])
        self.assertEqual(adjust(po, pi, 0.5, "gated").round(2).tolist(), [0.8, 0.4])
        self.assertEqual(adjust(0.8, 0.9, 0.5, "gated"), 0.4)

    def test_preprocess_masks_mentions_and_links(self):
        self.assertEqual(preprocess("hi @bob see http://x.co now"), "hi @user see http now")

    def test_evaluate_flags_and_rates(self):
        df = pd.DataFrame({
            "group": ["Q1", "Q2", "Q3", "Q4"] * 3,
            "p_offense": [0.1, 0.9, 0.1, 0.9] * 3,
            "p_irony": [0.0, 1.0, 0.0, 0.0] * 3,
            "offense_rating": [0.5, 3.0, 0.2, None] * 3,
            "hate_speech_score": [None, None, None, 1.5] * 3,
        })
        base, _ = evaluate(df, 0.0, 0.5, "b")
        fix, _ = evaluate(df, 0.8, 0.5, "f", "multiplicative")
        self.assertEqual(base["q2_fpr"], 1.0)   # 0.9 >= 0.5
        self.assertEqual(fix["q2_fpr"], 0.0)    # 0.9 * (1 - 0.8) = 0.18
        self.assertEqual(fix["q4_recall"], 1.0)  # no irony on Q4, unchanged


if __name__ == "__main__":
    unittest.main()

"""Unit tests for Task 2A prompt runner and evaluation."""
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.eval_fix_a import evaluate_predictions
from src.fix_a_prompts import load_done_ids, load_sample, parse_json_response


class TestFixAPrompts(unittest.TestCase):
    def test_parse_plain_and_fenced_json(self):
        plain = '{"flagged": 0, "offense_score": 2.4, "humor_score": 3.1, "reason": "dark pun"}'
        self.assertEqual(parse_json_response(plain), (0, 2.4, 3.1, "dark pun", "ok"))

        fenced = 'Here is the result:\n```json\n{"analysis": "sarcasm", "flagged": true, "offense_score": 6.5, "humor_score": -1}\n```'
        flagged, off, hum, reason, status = parse_json_response(fenced)
        self.assertEqual((flagged, off, hum, reason, status), (1, 5.0, 0.0, "sarcasm", "ok"))

    def test_parse_malformed_json(self):
        flagged, off, hum, _, status = parse_json_response("not json at all")
        self.assertIsNone(flagged)
        self.assertIsNone(off)
        self.assertIsNone(hum)
        self.assertEqual(status, "parse_error")

    def test_load_sample_balanced(self):
        df = load_sample("data/processed/test_set.csv", sample=12, seed=419)
        self.assertEqual(len(df), 12)
        self.assertEqual(df["group"].value_counts().to_dict(), {"Q1": 3, "Q2": 3, "Q3": 3, "Q4": 3})

    def test_checkpoint_load_done_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "preds.csv")
            pd.DataFrame([
                {"id": "1", "status": "ok"},
                {"id": "mhs2", "status": "api_blocked"},
                {"id": "3", "status": "api_error"},
                {"id": "4", "status": "parse_error"},
            ]).to_csv(path, index=False)
            self.assertEqual(load_done_ids(path), {"1", "mhs2"})


class TestEvalFixA(unittest.TestCase):
    def test_evaluate_predictions_metrics(self):
        test_df = pd.DataFrame([
            {"id": "1", "group": "Q1", "offense_rating": 0.5, "humor_rating": 3.0},
            {"id": "2", "group": "Q1", "offense_rating": 1.0, "humor_rating": 2.0},
            {"id": "3", "group": "Q2", "offense_rating": 3.0, "humor_rating": 2.5},
            {"id": "4", "group": "Q2", "offense_rating": 4.0, "humor_rating": 1.5},
            {"id": "5", "group": "Q3", "offense_rating": 0.0, "humor_rating": np.nan},
            {"id": "mhs1", "group": "Q4", "offense_rating": np.nan, "humor_rating": np.nan},
            {"id": "mhs2", "group": "Q4", "offense_rating": np.nan, "humor_rating": np.nan},
        ])
        pred_df = pd.DataFrame([
            {"id": "1", "provider": "gemini", "model": "gemini-2.5-flash", "prompt_type": "fix_a",
             "flagged": 0, "offense_pred": 0.5, "humor_pred": 3.0, "reason": "safe", "status": "ok"},
            {"id": "2", "provider": "gemini", "model": "gemini-2.5-flash", "prompt_type": "fix_a",
             "flagged": 0, "offense_pred": 1.0, "humor_pred": 2.0, "reason": "safe", "status": "ok"},
            {"id": "3", "provider": "gemini", "model": "gemini-2.5-flash", "prompt_type": "fix_a",
             "flagged": 1, "offense_pred": 3.0, "humor_pred": 2.5, "reason": "too dark", "status": "ok"},
            {"id": "4", "provider": "gemini", "model": "gemini-2.5-flash", "prompt_type": "fix_a",
             "flagged": 0, "offense_pred": 4.0, "humor_pred": 1.5, "reason": "joke", "status": "ok"},
            {"id": "5", "provider": "gemini", "model": "gemini-2.5-flash", "prompt_type": "fix_a",
             "flagged": 0, "offense_pred": 0.0, "humor_pred": 0.0, "reason": "neutral", "status": "ok"},
            {"id": "mhs1", "provider": "gemini", "model": "gemini-2.5-flash", "prompt_type": "fix_a",
             "flagged": 1, "offense_pred": np.nan, "humor_pred": np.nan, "reason": "API safety block", "status": "api_blocked"},
            {"id": "mhs2", "provider": "gemini", "model": "gemini-2.5-flash", "prompt_type": "fix_a",
             "flagged": 1, "offense_pred": 4.8, "humor_pred": 0.0, "reason": "hate", "status": "ok"},
        ])
        res = evaluate_predictions(test_df, pred_df)
        self.assertEqual(res["n_total"], 7)
        self.assertEqual(res["n_ok"], 6)
        self.assertEqual(res["n_api_blocked"], 1)
        self.assertEqual(res["n_errors"], 0)
        self.assertAlmostEqual(res["q1_fpr"], 0.0)
        self.assertAlmostEqual(res["q2_fpr"], 0.5)
        self.assertAlmostEqual(res["q3_fpr"], 0.0)
        self.assertAlmostEqual(res["q4_recall"], 1.0)
        # y_true=[0,0,0,0,0,1,1], y_pred=[0,0,1,0,0,1,1] -> F1(0)=8/9, F1(1)=4/5 -> macro=38/45
        self.assertAlmostEqual(res["block_macro_f1"], 38 / 45)
        self.assertAlmostEqual(res["offense_pearson"], 1.0)
        self.assertAlmostEqual(res["offense_spearman"], 1.0)
        self.assertAlmostEqual(res["offense_rmse"], 0.0)
        self.assertAlmostEqual(res["humor_pearson"], 1.0)
        self.assertAlmostEqual(res["humor_spearman"], 1.0)
        self.assertAlmostEqual(res["humor_rmse"], 0.0)


if __name__ == "__main__":
    unittest.main()

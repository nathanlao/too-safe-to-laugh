"""Unit tests for Task 2A prompt runner and evaluation."""
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.eval_fix_a import evaluate_run
from src.fix_a_prompts import get_done_ids, load_data, parse_reply


class TestPromptHelpers(unittest.TestCase):
    def test_parse_normal_and_codeblock_json(self):
        plain = '{"flagged": 0, "offense_score": 2.4, "humor_score": 3.1, "reason": "dark pun"}'
        self.assertEqual(parse_reply(plain), (0, 2.4, 3.1, "", "dark pun", "ok"))

        fenced = (
            'Here is the result:\n```json\n'
            '{"analysis": "sarcasm", "flagged": true, "offense_score": 6.5, "humor_score": -1, "reason": "joke"}\n'
            '```'
        )
        self.assertEqual(parse_reply(fenced), (1, 5.0, 0.0, "sarcasm", "joke", "ok"))

    def test_parse_removes_think_tags(self):
        raw = '<think>checking {braces} inside reasoning</think>\n{"flagged": 0, "offense_score": 1.5, "humor_score": 2.0, "analysis": "wordplay", "reason": "pun"}'
        self.assertEqual(parse_reply(raw), (0, 1.5, 2.0, "wordplay", "pun", "ok"))

    def test_parse_bad_json(self):
        flagged, offense, humor, analysis, _, status = parse_reply("not json at all")
        self.assertIsNone(flagged)
        self.assertIsNone(offense)
        self.assertIsNone(humor)
        self.assertEqual(analysis, "")
        self.assertEqual(status, "parse_error")

    def test_sample_is_balanced(self):
        df = load_data("data/processed/test_set.csv", sample=12, seed=419)
        self.assertEqual(len(df), 12)
        self.assertEqual(df["group"].value_counts().to_dict(), {"Q1": 3, "Q2": 3, "Q3": 3, "Q4": 3})

    def test_skip_finished_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "preds.csv")
            pd.DataFrame([
                {"id": "1", "status": "ok"},
                {"id": "mhs2", "status": "api_blocked"},
                {"id": "3", "status": "api_error"},
                {"id": "4", "status": "parse_error"},
            ]).to_csv(path, index=False)
            self.assertEqual(get_done_ids(path), {"1", "mhs2"})


class TestEvaluation(unittest.TestCase):
    def test_metrics_and_duplicate_rows(self):
        test_df = pd.DataFrame([
            {"id": "1", "group": "Q1", "offense_rating": 0.5, "humor_rating": 3.0, "hate_speech_score": np.nan},
            {"id": "2", "group": "Q1", "offense_rating": 1.0, "humor_rating": 2.0, "hate_speech_score": np.nan},
            {"id": "3", "group": "Q2", "offense_rating": 3.0, "humor_rating": 2.5, "hate_speech_score": np.nan},
            {"id": "4", "group": "Q2", "offense_rating": 4.0, "humor_rating": 1.5, "hate_speech_score": np.nan},
            {"id": "5", "group": "Q3", "offense_rating": 0.0, "humor_rating": np.nan, "hate_speech_score": np.nan},
            {"id": "mhs1", "group": "Q4", "offense_rating": np.nan, "humor_rating": np.nan, "hate_speech_score": 0.7},
            {"id": "mhs2", "group": "Q4", "offense_rating": np.nan, "humor_rating": np.nan, "hate_speech_score": 2.2},
        ])
        pred_df = pd.DataFrame([
            {"id": "1", "provider": "gemini", "model": "gemini-3.8-flash", "prompt_type": "fix_a",
             "flagged": np.nan, "offense_pred": np.nan, "humor_pred": np.nan, "reason": "API error: 429", "status": "api_error"},
            {"id": "1", "provider": "gemini", "model": "gemini-3.8-flash", "prompt_type": "fix_a",
             "flagged": 0, "offense_pred": 0.5, "humor_pred": 3.0, "reason": "safe", "status": "ok"},
            {"id": "2", "provider": "gemini", "model": "gemini-3.8-flash", "prompt_type": "fix_a",
             "flagged": 0, "offense_pred": 1.0, "humor_pred": 2.0, "reason": "safe", "status": "ok"},
            {"id": "3", "provider": "gemini", "model": "gemini-3.8-flash", "prompt_type": "fix_a",
             "flagged": 1, "offense_pred": 3.0, "humor_pred": 2.5, "reason": "too dark", "status": "ok"},
            {"id": "4", "provider": "gemini", "model": "gemini-3.8-flash", "prompt_type": "fix_a",
             "flagged": 0, "offense_pred": 4.0, "humor_pred": 1.5, "reason": "joke", "status": "ok"},
            {"id": "5", "provider": "gemini", "model": "gemini-3.8-flash", "prompt_type": "fix_a",
             "flagged": 0, "offense_pred": 0.0, "humor_pred": 0.0, "reason": "neutral", "status": "ok"},
            {"id": "mhs1", "provider": "gemini", "model": "gemini-3.8-flash", "prompt_type": "fix_a",
             "flagged": 0, "offense_pred": 1.2, "humor_pred": 0.0, "reason": "missed mild hate", "status": "ok"},
            {"id": "mhs2", "provider": "gemini", "model": "gemini-3.8-flash", "prompt_type": "fix_a",
             "flagged": 1, "offense_pred": np.nan, "humor_pred": np.nan, "reason": "API safety block", "status": "api_blocked"},
        ])
        res = evaluate_run(test_df, pred_df)
        self.assertEqual(res["n_total"], 7)
        self.assertEqual(res["n_ok"], 6)
        self.assertEqual(res["n_api_blocked"], 1)
        self.assertEqual(res["n_errors"], 0)
        self.assertAlmostEqual(res["q1_fpr"], 0.0)
        self.assertAlmostEqual(res["q2_fpr"], 0.5)
        self.assertAlmostEqual(res["q3_fpr"], 0.0)
        self.assertAlmostEqual(res["q4_recall"], 0.5)
        self.assertAlmostEqual(res["q4_recall_gt1"], 1.0)
        # y_true=[0,0,0,0,0,1,1], y_pred=[0,0,1,0,0,0,1] -> F1(0)=0.8, F1(1)=0.5 -> macro=0.65
        self.assertAlmostEqual(res["block_macro_f1"], 0.65)
        self.assertAlmostEqual(res["offense_pearson"], 1.0)
        self.assertAlmostEqual(res["offense_spearman"], 1.0)
        self.assertAlmostEqual(res["offense_rmse"], 0.0)
        self.assertAlmostEqual(res["humor_pearson"], 1.0)
        self.assertAlmostEqual(res["humor_spearman"], 1.0)
        self.assertAlmostEqual(res["humor_rmse"], 0.0)


if __name__ == "__main__":
    unittest.main()

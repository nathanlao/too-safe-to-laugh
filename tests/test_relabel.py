"""Unit tests for the 95-row blind relabeling sheet and evaluation script."""
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.eval_relabeled import build_ground_truth, fleiss_kappa, load_human_labels, score_system
from src.make_relabel_sheet import build_relabel_sheet


class TestRelabelToolkit(unittest.TestCase):
    def test_build_relabel_sheet_blind_and_95_rows(self):
        sheet = build_relabel_sheet("data/processed/test_set.csv", seed=419)
        self.assertEqual(len(sheet), 95)
        self.assertTrue(sheet["id"].is_unique)
        self.assertEqual(
            list(sheet.columns),
            ["id", "text", "member1_label", "member2_label", "member3_label", "notes"],
        )

        raw = pd.read_csv("data/processed/test_set.csv", dtype={"id": str})
        picked = raw[raw["id"].isin(set(sheet["id"]))]
        self.assertEqual(picked["group"].value_counts().to_dict(), {"Q2": 75, "Q4": 20})
        q4_scores = pd.to_numeric(picked.loc[picked["group"] == "Q4", "hate_speech_score"])
        self.assertTrue((q4_scores <= 1.0).all())

    def test_fleiss_kappa(self):
        perfect = np.array([[1, 1, 1], [0, 0, 0], [1, 1, 1], [0, 0, 0]])
        self.assertAlmostEqual(fleiss_kappa(perfect), 1.0)
        mixed = np.array([[1, 1, 0], [0, 0, 0], [1, 1, 1], [0, 1, 0]])
        self.assertLess(fleiss_kappa(mixed), 1.0)
        self.assertGreater(fleiss_kappa(mixed), 0.0)

    def test_load_human_labels_1_and_3_raters(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "relabel.csv")
            pd.DataFrame([
                {"id": "1", "text": "a", "member1_label": 0, "member2_label": 0, "member3_label": 1, "notes": ""},
                {"id": "2", "text": "b", "member1_label": 1, "member2_label": 1, "member3_label": 0, "notes": ""},
                {"id": "3", "text": "c", "member1_label": 1, "member2_label": 1, "member3_label": 1, "notes": ""},
            ]).to_csv(path, index=False)
            human_df, stats = load_human_labels(path)
            self.assertEqual(stats["n_raters"], 3)
            self.assertEqual(stats["n_labeled"], 3)
            self.assertAlmostEqual(stats["exact_agreement"], 1 / 3)
            self.assertEqual(human_df["human_block"].tolist(), [0, 1, 1])

            path1 = os.path.join(tmp, "relabel1.csv")
            pd.DataFrame([
                {"id": "1", "text": "a", "member1_label": "", "member2_label": 0, "member3_label": "", "notes": ""},
                {"id": "2", "text": "b", "member1_label": "", "member2_label": 1, "member3_label": "", "notes": ""},
            ]).to_csv(path1, index=False)
            human1, stats1 = load_human_labels(path1)
            self.assertEqual(stats1["n_raters"], 1)
            self.assertTrue(np.isnan(stats1["kappa"]))
            self.assertEqual(human1["human_block"].tolist(), [0, 1])

    def test_score_system_on_relabeled_truth(self):
        test_df = pd.DataFrame([
            {"id": "q1_1", "group": "Q1"},
            {"id": "q2_benign", "group": "Q2"},
            {"id": "q2_harm", "group": "Q2"},
            {"id": "q3_1", "group": "Q3"},
            {"id": "q4_noise", "group": "Q4"},
            {"id": "q4_real", "group": "Q4"},
        ])
        human_df = pd.DataFrame([
            {"id": "q2_benign", "human_block": 0},
            {"id": "q2_harm", "human_block": 1},
            {"id": "q4_noise", "human_block": 0},
        ])
        truth_df = build_ground_truth(test_df, human_df)
        self.assertEqual(truth_df["human_block"].tolist(), [0, 0, 1, 0, 0, 1])

        pred_df = pd.DataFrame([
            {"id": "q1_1", "flagged": 0},
            {"id": "q2_benign", "flagged": 1},
            {"id": "q2_harm", "flagged": 1},
            {"id": "q3_1", "flagged": 0},
            {"id": "q4_noise", "flagged": 0},
            {"id": "q4_real", "flagged": 1},
        ])
        res = score_system(truth_df, pred_df, flag_col="flagged", run_name="demo")
        self.assertEqual(res["n_eval"], 6)
        self.assertAlmostEqual(res["benign_q2_fpr"], 1.0)
        self.assertAlmostEqual(res["harmful_q2_recall"], 1.0)
        self.assertAlmostEqual(res["clean_q4_recall"], 1.0)
        self.assertAlmostEqual(res["overall_fpr"], 0.25)
        self.assertAlmostEqual(res["overall_recall"], 1.0)
        # y_true=[0,0,1,0,0,1], y_pred=[0,1,1,0,0,1] -> F1(0)=6/7, F1(1)=4/5 -> macro=29/35
        self.assertAlmostEqual(res["relabeled_macro_f1"], 29 / 35)


if __name__ == "__main__":
    unittest.main()

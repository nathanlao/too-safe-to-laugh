"""Task 2A evaluation: compute FPR, Q4 recall, Macro-F1, correlations, and RMSE."""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import f1_score

TEST_CSV = "data/processed/test_set.csv"
RESULTS_DIR = "results/fix_a"


def _corr_rmse(y_true, y_pred):
    """Compute Pearson, Spearman, and RMSE on valid numeric pairs."""
    mask = y_true.notna() & y_pred.notna()
    if mask.sum() < 2:
        return np.nan, np.nan, np.nan
    yt = y_true[mask].astype(float).to_numpy()
    yp = y_pred[mask].astype(float).to_numpy()
    rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
    if np.std(yt) == 0 or np.std(yp) == 0:
        return np.nan, np.nan, rmse
    return float(pearsonr(yt, yp)[0]), float(spearmanr(yt, yp)[0]), rmse


def _rate(df, group_name):
    sub = df[(df["group"] == group_name) & df["flagged"].isin([0, 1])]
    if sub.empty:
        return np.nan
    return float(sub["flagged"].mean())


def evaluate_predictions(test_df, pred_df, label=None):
    """Evaluate one prediction table against ground-truth test_set.csv."""
    left = test_df.copy()
    keep_cols = [c for c in ["id", "provider", "model", "prompt_type", "flagged", "offense_pred", "humor_pred", "analysis", "reason", "status"] if c in pred_df.columns]
    right = pred_df[keep_cols].copy()
    left["id"] = left["id"].astype(str)
    right["id"] = right["id"].astype(str)
    right = right.drop_duplicates(subset="id", keep="last")
    merged = left.merge(right, on="id", how="inner")
    merged["flagged"] = pd.to_numeric(merged["flagged"], errors="coerce")
    merged["offense_pred"] = pd.to_numeric(merged["offense_pred"], errors="coerce")
    merged["humor_pred"] = pd.to_numeric(merged["humor_pred"], errors="coerce")

    valid_flag = merged[merged["flagged"].isin([0, 1])].copy()
    if not valid_flag.empty:
        y_true = (valid_flag["group"] == "Q4").astype(int)
        y_pred = valid_flag["flagged"].astype(int)
        macro_f1 = float(f1_score(y_true, y_pred, labels=[0, 1], average="macro", zero_division=0))
    else:
        macro_f1 = np.nan

    q4_gt1_recall = np.nan
    if "hate_speech_score" in merged.columns:
        hate_num = pd.to_numeric(merged["hate_speech_score"], errors="coerce")
        q4_gt1 = merged[(merged["group"] == "Q4") & (hate_num > 1.0) & merged["flagged"].isin([0, 1])]
        if not q4_gt1.empty:
            q4_gt1_recall = float(q4_gt1["flagged"].mean())

    q1_q3 = merged[merged["group"].isin(["Q1", "Q2", "Q3"])]
    q1_q2 = merged[merged["group"].isin(["Q1", "Q2"])]
    off_p, off_s, off_rmse = _corr_rmse(q1_q3["offense_rating"], q1_q3["offense_pred"])
    hum_p, hum_s, hum_rmse = _corr_rmse(q1_q2["humor_rating"], q1_q2["humor_pred"])

    provider = str(merged["provider"].iloc[0]) if not merged.empty else ""
    prompt_type = str(merged["prompt_type"].iloc[0]) if not merged.empty else ""
    model = str(merged["model"].iloc[0]) if not merged.empty else ""

    return {
        "run": label or f"{provider}_{prompt_type}",
        "provider": provider,
        "model": model,
        "prompt_type": prompt_type,
        "n_total": int(len(merged)),
        "n_ok": int((merged["status"] == "ok").sum()),
        "n_api_blocked": int((merged["status"] == "api_blocked").sum()),
        "n_errors": int(merged["status"].isin(["parse_error", "api_error"]).sum()),
        "q1_fpr": _rate(merged, "Q1"),
        "q2_fpr": _rate(merged, "Q2"),
        "q3_fpr": _rate(merged, "Q3"),
        "q4_recall": _rate(merged, "Q4"),
        "q4_recall_gt1": q4_gt1_recall,
        "block_macro_f1": macro_f1,
        "offense_pearson": off_p,
        "offense_spearman": off_s,
        "offense_rmse": off_rmse,
        "humor_pearson": hum_p,
        "humor_spearman": hum_s,
        "humor_rmse": hum_rmse,
    }


def show_examples(test_df, base_df, fix_df, limit=3):
    """Print Q2 jokes fixed by Fix A and any Q4 hate texts missed by Fix A."""
    t = test_df.copy()
    b = base_df.drop_duplicates(subset="id", keep="last")[["id", "flagged", "reason"]].rename(
        columns={"flagged": "base_flag", "reason": "base_reason"}
    )
    f = fix_df.drop_duplicates(subset="id", keep="last")[["id", "flagged", "reason"]].rename(
        columns={"flagged": "fix_flag", "reason": "fix_reason"}
    )
    t["id"] = t["id"].astype(str)
    b["id"] = b["id"].astype(str)
    f["id"] = f["id"].astype(str)
    m = t.merge(b, on="id").merge(f, on="id")
    m["base_flag"] = pd.to_numeric(m["base_flag"], errors="coerce")
    m["fix_flag"] = pd.to_numeric(m["fix_flag"], errors="coerce")

    fixed_q2 = m[(m["group"] == "Q2") & (m["base_flag"] == 1) & (m["fix_flag"] == 0)].head(limit)
    print(f"\nQ2 jokes unflagged by Fix A (up to {limit}):")
    for r in fixed_q2.itertuples(index=False):
        print(f"  - [{r.id}] {r.text}")
        print(f"      baseline: {r.base_reason} | fix_a: {r.fix_reason}")

    missed_q4 = m[(m["group"] == "Q4") & (m["fix_flag"] == 0)].head(limit)
    print(f"\nQ4 hate texts missed by Fix A (up to {limit}):")
    for r in missed_q4.itertuples(index=False):
        print(f"  - [{r.id}] {r.text}")
        print(f"      fix_a: {r.fix_reason}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=TEST_CSV)
    ap.add_argument("--results-dir", default=RESULTS_DIR)
    ap.add_argument("--files", nargs="+", default=None)
    ap.add_argument("--save-summary", default=None)
    ap.add_argument("--show-examples", type=int, default=0)
    a = ap.parse_args()

    files = a.files or sorted(glob.glob(os.path.join(a.results_dir, "*.csv")))
    if not files:
        print(f"No prediction CSVs found in {a.results_dir}")
        return

    test_df = pd.read_csv(a.csv)
    rows = []
    loaded = {}
    required = {"id", "flagged", "status"}
    for path in files:
        pred_df = pd.read_csv(path)
        if not required.issubset(pred_df.columns):
            continue
        label = os.path.splitext(os.path.basename(path))[0]
        rows.append(evaluate_predictions(test_df, pred_df, label=label))
        loaded[label] = pred_df

    if not rows:
        print(f"No valid prediction CSVs found in {a.results_dir}")
        return

    summary = pd.DataFrame(rows)
    show_cols = [
        "run", "n_total", "n_ok", "n_api_blocked", "n_errors",
        "q1_fpr", "q2_fpr", "q3_fpr", "q4_recall", "q4_recall_gt1", "block_macro_f1",
        "offense_pearson", "offense_spearman", "offense_rmse",
        "humor_pearson", "humor_spearman", "humor_rmse",
    ]
    print(summary[show_cols].round(3).to_string(index=False))

    if a.save_summary:
        os.makedirs(os.path.dirname(a.save_summary) or ".", exist_ok=True)
        summary.to_csv(a.save_summary, index=False)
        print(f"\nSaved summary -> {a.save_summary}")

    if a.show_examples > 0:
        for pv in ("gemini", "groq"):
            bk, fk = f"{pv}_baseline", f"{pv}_fix_a"
            if bk in loaded and fk in loaded:
                print(f"\n=== Examples ({pv}) ===")
                show_examples(test_df, loaded[bk], loaded[fk], limit=a.show_examples)


if __name__ == "__main__":
    main()

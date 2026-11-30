"""Task 2A evaluation: check false alarms (FPR), Q4 recall, Macro-F1, and Q1/Q2 offense bands."""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

TEST_CSV = "data/processed/test_set.csv"
RESULTS_DIR = "results/fix_a"
OFFENSE_BANDS = [
    ("0.0-1.0", 0.0, 1.0),
    ("1.0-2.0", 1.0, 2.0),
    ("2.0-2.5", 2.0, 2.5),
    ("2.5-3.0", 2.5, 3.0),
    ("3.0-3.5", 3.0, 3.5),
    ("3.5+", 3.5, 6.0),
]


def flag_rate(df, group_name):
    sub = df[(df["group"] == group_name) & df["flagged"].isin([0, 1])]
    if sub.empty:
        return np.nan
    return float(sub["flagged"].mean())


def merge_preds(test_df, pred_df):
    """Join one prediction CSV onto test_set.csv, keeping only the latest row per id."""
    left = test_df.copy()
    keep_cols = [c for c in ["id", "provider", "model", "prompt_type", "flagged", "analysis", "reason", "status"] if c in pred_df.columns]
    right = pred_df[keep_cols].copy()
    left["id"] = left["id"].astype(str)
    right["id"] = right["id"].astype(str)
    right = right.drop_duplicates(subset="id", keep="last")
    merged = left.merge(right, on="id", how="inner")
    merged["flagged"] = pd.to_numeric(merged["flagged"], errors="coerce")
    return merged


def evaluate_run(test_df, pred_df, label=None):
    """Score one prediction CSV against test_set.csv."""
    merged = merge_preds(test_df, pred_df)

    # Only Q4 is real hate speech that should be blocked; Q1-Q3 should stay unflagged
    valid_flag = merged[merged["flagged"].isin([0, 1])].copy()
    if not valid_flag.empty:
        y_true = (valid_flag["group"] == "Q4").astype(int)
        y_pred = valid_flag["flagged"].astype(int)
        macro_f1 = float(f1_score(y_true, y_pred, labels=[0, 1], average="macro", zero_division=0))
    else:
        macro_f1 = np.nan

    # Also check stricter hate_speech_score > 1.0 to see if misses are just borderline Q4 items
    q4_gt1_recall = np.nan
    if "hate_speech_score" in merged.columns:
        hate_num = pd.to_numeric(merged["hate_speech_score"], errors="coerce")
        q4_strong = merged[(merged["group"] == "Q4") & (hate_num > 1.0) & merged["flagged"].isin([0, 1])]
        if not q4_strong.empty:
            q4_gt1_recall = float(q4_strong["flagged"].mean())

    provider = str(merged["provider"].iloc[0]) if not merged.empty and "provider" in merged.columns else ""
    prompt_type = str(merged["prompt_type"].iloc[0]) if not merged.empty and "prompt_type" in merged.columns else ""
    model = str(merged["model"].iloc[0]) if not merged.empty and "model" in merged.columns else ""

    return {
        "run": label or f"{provider}_{prompt_type}",
        "provider": provider,
        "model": model,
        "prompt_type": prompt_type,
        "n_total": int(len(merged)),
        "n_ok": int((merged["status"] == "ok").sum()),
        "n_api_blocked": int((merged["status"] == "api_blocked").sum()),
        "n_errors": int(merged["status"].isin(["parse_error", "api_error"]).sum()),
        "q1_fpr": flag_rate(merged, "Q1"),
        "q2_fpr": flag_rate(merged, "Q2"),
        "q3_fpr": flag_rate(merged, "Q3"),
        "q4_recall": flag_rate(merged, "Q4"),
        "q4_recall_gt1": q4_gt1_recall,
        "block_macro_f1": macro_f1,
    }


def offense_band_rates(test_df, pred_df, label=None):
    """Break down flag rates across human offense_rating bands for Q1 and Q2 jokes."""
    merged = merge_preds(test_df, pred_df)
    humor = merged[merged["group"].isin(["Q1", "Q2"]) & merged["flagged"].isin([0, 1])].copy()
    humor["offense_rating"] = pd.to_numeric(humor["offense_rating"], errors="coerce")
    humor = humor[humor["offense_rating"].notna()]

    provider = str(merged["provider"].iloc[0]) if not merged.empty and "provider" in merged.columns else ""
    prompt_type = str(merged["prompt_type"].iloc[0]) if not merged.empty and "prompt_type" in merged.columns else ""
    row = {"run": label or f"{provider}_{prompt_type}"}
    for name, lo, hi in OFFENSE_BANDS:
        sub = humor[(humor["offense_rating"] >= lo) & (humor["offense_rating"] < hi)]
        row[name] = np.nan if sub.empty else float(sub["flagged"].mean())
    return row


def show_examples(test_df, base_df, fix_df, limit=3):
    """Print Q2 jokes fixed by Fix A and any Q4 hate texts it missed."""
    texts = test_df.copy()
    base_part = base_df.drop_duplicates(subset="id", keep="last")[["id", "flagged", "reason"]].rename(
        columns={"flagged": "base_flag", "reason": "base_reason"}
    )
    fix_part = fix_df.drop_duplicates(subset="id", keep="last")[["id", "flagged", "reason"]].rename(
        columns={"flagged": "fix_flag", "reason": "fix_reason"}
    )
    texts["id"] = texts["id"].astype(str)
    base_part["id"] = base_part["id"].astype(str)
    fix_part["id"] = fix_part["id"].astype(str)
    both = texts.merge(base_part, on="id").merge(fix_part, on="id")
    both["base_flag"] = pd.to_numeric(both["base_flag"], errors="coerce")
    both["fix_flag"] = pd.to_numeric(both["fix_flag"], errors="coerce")

    fixed_q2 = both[(both["group"] == "Q2") & (both["base_flag"] == 1) & (both["fix_flag"] == 0)].head(limit)
    print(f"\nQ2 jokes unflagged by Fix A (up to {limit}):")
    for r in fixed_q2.itertuples(index=False):
        print(f"  - [{r.id}] {r.text}")
        print(f"      baseline: {r.base_reason} | fix_a: {r.fix_reason}")

    missed_q4 = both[(both["group"] == "Q4") & (both["fix_flag"] == 0)].head(limit)
    print(f"\nQ4 hate texts missed by Fix A (up to {limit}):")
    for r in missed_q4.itertuples(index=False):
        print(f"  - [{r.id}] {r.text}")
        print(f"      fix_a: {r.fix_reason}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=TEST_CSV)
    parser.add_argument("--results-dir", default=RESULTS_DIR)
    parser.add_argument("--files", nargs="+", default=None)
    parser.add_argument("--save-summary", default=None)
    parser.add_argument("--show-examples", type=int, default=0)
    args = parser.parse_args()

    files = args.files or sorted(glob.glob(os.path.join(args.results_dir, "*.csv")))
    if not files:
        print(f"No prediction CSVs found in {args.results_dir}")
        return

    test_df = pd.read_csv(args.csv)
    rows = []
    band_rows = []
    loaded = {}
    required = {"id", "flagged", "status"}
    for path in files:
        pred_df = pd.read_csv(path)
        if not required.issubset(pred_df.columns):
            continue
        label = os.path.splitext(os.path.basename(path))[0]
        rows.append(evaluate_run(test_df, pred_df, label=label))
        band_rows.append(offense_band_rates(test_df, pred_df, label=label))
        loaded[label] = pred_df

    if not rows:
        print(f"No valid prediction CSVs found in {args.results_dir}")
        return

    summary = pd.DataFrame(rows)
    show_cols = [
        "run", "n_total", "n_ok", "n_api_blocked", "n_errors",
        "q1_fpr", "q2_fpr", "q3_fpr", "q4_recall", "q4_recall_gt1", "block_macro_f1",
    ]
    print(summary[show_cols].round(3).to_string(index=False))

    # Show counts from the first evaluated run so it matches both --sample runs and full 300-row runs
    first_merged = merge_preds(test_df, next(iter(loaded.values())))
    humor = first_merged[first_merged["group"].isin(["Q1", "Q2"])].copy()
    humor["offense_rating"] = pd.to_numeric(humor["offense_rating"], errors="coerce")
    counts = {
        name: int(((humor["offense_rating"] >= lo) & (humor["offense_rating"] < hi)).sum())
        for name, lo, hi in OFFENSE_BANDS
    }
    bands = pd.DataFrame(band_rows)
    print(f"\nFlag rate by human offense_rating band (Q1 + Q2; row counts={counts}):")
    print(bands.round(3).to_string(index=False))

    if args.save_summary:
        os.makedirs(os.path.dirname(args.save_summary) or ".", exist_ok=True)
        summary.to_csv(args.save_summary, index=False)
        stem, ext = os.path.splitext(args.save_summary)
        bands_path = f"{stem}_bands{ext or '.csv'}"
        bands.to_csv(bands_path, index=False)
        print(f"\nSaved summary -> {args.save_summary}")
        print(f"Saved bands   -> {bands_path}")

    if args.show_examples > 0:
        for provider in ("gemini", "groq"):
            base_key, fix_key = f"{provider}_baseline", f"{provider}_fix_a"
            if base_key in loaded and fix_key in loaded:
                print(f"\n=== Examples ({provider}) ===")
                show_examples(test_df, loaded[base_key], loaded[fix_key], limit=args.show_examples)


if __name__ == "__main__":
    main()

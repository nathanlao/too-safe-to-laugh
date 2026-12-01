"""Task 2B: irony-recalibration formulas on top of RoBERTa scores, evaluated like Fix A.

Three ways to lower the offense probability when the irony detector says "this is a joke":
  multiplicative:  adjusted = p_offense * (1 - param * p_irony)
  subtractive:     adjusted = max(0, p_offense - param * p_irony)
  gated:           adjusted = p_offense * (1 - param) if p_irony >= 0.5 else p_offense
flagged = adjusted >= threshold. param = 0 is the plain offense-detector baseline (no Fix B).
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import f1_score, roc_auc_score

from src.eval_fix_a import OFFENSE_BANDS

TEST_CSV = "data/processed/test_set.csv"
SCORES_CSV = "results/fix_b/scores.csv"
OUT_DIR = "results/fix_b"
# Default parameter per variant, fixed before looking at results (sweeps show sensitivity)
VARIANTS = {"multiplicative": 0.5, "subtractive": 0.25, "gated": 0.5}
SWEEP_PARAMS = {
    "multiplicative": (0.0, 0.25, 0.5, 0.75, 1.0),
    "subtractive": (0.0, 0.1, 0.25, 0.5, 0.75),
    "gated": (0.0, 0.25, 0.5, 0.75, 1.0),
}
DEFAULT_THRESHOLD = 0.5  # the classifier's own decision boundary
GATE_IRONY = 0.5


def adjust(p_offense, p_irony, param, variant="multiplicative"):
    if variant == "multiplicative":
        return p_offense * (1.0 - param * p_irony)
    if variant == "subtractive":
        return (p_offense - param * p_irony).clip(lower=0.0) if hasattr(p_offense, "clip") else max(0.0, p_offense - param * p_irony)
    if variant == "gated":
        if hasattr(p_offense, "where"):
            return p_offense.where(p_irony < GATE_IRONY, p_offense * (1.0 - param))
        return p_offense * (1.0 - param) if p_irony >= GATE_IRONY else p_offense
    raise ValueError(f"Unknown variant: {variant}")


def evaluate(df, param, threshold, label, variant="multiplicative"):
    """df needs group, p_offense, p_irony (+ offense_rating, hate_speech_score from test_set)."""
    d = df.copy()
    d["adjusted"] = adjust(d["p_offense"], d["p_irony"], param, variant)
    d["flagged"] = (d["adjusted"] >= threshold).astype(int)

    def rate(g):
        sub = d[d["group"] == g]
        return float(sub["flagged"].mean()) if len(sub) else np.nan

    y_true = (d["group"] == "Q4").astype(int)
    macro_f1 = float(f1_score(y_true, d["flagged"], labels=[0, 1], average="macro", zero_division=0))

    strong = d[(d["group"] == "Q4") & (pd.to_numeric(d["hate_speech_score"], errors="coerce") > 1.0)]
    q4_gt1 = float(strong["flagged"].mean()) if len(strong) else np.nan

    # How well does the adjusted score separate dark jokes (Q2) from real hate (Q4)? Threshold-free.
    q2q4 = d[d["group"].isin(["Q2", "Q4"])]
    auc_q2_q4 = float(roc_auc_score((q2q4["group"] == "Q4").astype(int), q2q4["adjusted"]))

    # Agreement with human offense_rating on the HaHackathon groups only (Q4 has no 0-5 rating)
    hh = d[d["group"].isin(["Q1", "Q2", "Q3"])].copy()
    hh["offense_rating"] = pd.to_numeric(hh["offense_rating"], errors="coerce")
    hh = hh.dropna(subset=["offense_rating"])
    pear = float(pearsonr(hh["adjusted"], hh["offense_rating"])[0])
    spear = float(spearmanr(hh["adjusted"], hh["offense_rating"])[0])
    rmse = float(np.sqrt(np.mean((hh["adjusted"] * 5 - hh["offense_rating"]) ** 2)))  # prob scaled to 0-5

    return {
        "run": label, "variant": variant, "param": param, "threshold": threshold,
        "q1_fpr": rate("Q1"), "q2_fpr": rate("Q2"), "q3_fpr": rate("Q3"),
        "q4_recall": rate("Q4"), "q4_recall_gt1": q4_gt1, "block_macro_f1": macro_f1,
        "auc_q2_vs_q4": auc_q2_q4, "pearson_offense": pear, "spearman_offense": spear, "rmse_offense": rmse,
    }, d


def band_rates(d, label):
    humor = d[d["group"].isin(["Q1", "Q2"])].copy()
    humor["offense_rating"] = pd.to_numeric(humor["offense_rating"], errors="coerce")
    row = {"run": label}
    for name, lo, hi in OFFENSE_BANDS:
        sub = humor[(humor["offense_rating"] >= lo) & (humor["offense_rating"] < hi)]
        row[name] = np.nan if sub.empty else float(sub["flagged"].mean())
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=TEST_CSV)
    parser.add_argument("--scores", default=SCORES_CSV)
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--show-examples", type=int, default=0)
    args = parser.parse_args()

    test = pd.read_csv(args.csv)
    scores = pd.read_csv(args.scores)
    test["id"] = test["id"].astype(str)
    scores["id"] = scores["id"].astype(str)
    df = test.merge(scores[["id", "p_offense", "p_irony"]], on="id", how="inner")

    base, base_d = evaluate(df, 0.0, args.threshold, "roberta_baseline")
    rows, band_rows, details = [base], [band_rates(base_d, "roberta_baseline")], {}
    for variant, param in VARIANTS.items():
        label = f"fix_b_{variant}"
        row, d = evaluate(df, param, args.threshold, label, variant)
        rows.append(row)
        band_rows.append(band_rates(d, label))
        details[variant] = d
    summary, bands = pd.DataFrame(rows), pd.DataFrame(band_rows)

    # Sensitivity: each formula has a free parameter and the threshold is also a choice
    sweep = pd.DataFrame([
        evaluate(df, p, t, f"{v}_p{p}_t{t}", v)[0]
        for v, params in SWEEP_PARAMS.items()
        for p in params
        for t in (0.3, 0.5, 0.7)
    ])

    pd.set_option("display.width", 220)
    print(f"Loaded {len(df)} rows; threshold={args.threshold}; defaults={VARIANTS}\n")
    print(summary.round(3).to_string(index=False))
    print("\nFlag rate by human offense_rating band (Q1 + Q2):")
    print(bands.round(3).to_string(index=False))
    print("\nMean adjusted score by group:")
    means = pd.DataFrame({v: d.groupby("group")["adjusted"].mean() for v, d in details.items()})
    means.insert(0, "p_offense", base_d.groupby("group")["p_offense"].mean())
    means.insert(1, "p_irony", base_d.groupby("group")["p_irony"].mean())
    print(means.round(3).to_string())
    print("\nSensitivity sweep (threshold 0.5 rows):")
    show = sweep[sweep["threshold"] == 0.5]
    print(show[["variant", "param", "q1_fpr", "q2_fpr", "q3_fpr", "q4_recall", "block_macro_f1", "auc_q2_vs_q4"]].round(3).to_string(index=False))

    os.makedirs(args.out_dir, exist_ok=True)
    summary.to_csv(os.path.join(args.out_dir, "summary.csv"), index=False)
    bands.to_csv(os.path.join(args.out_dir, "summary_bands.csv"), index=False)
    sweep.to_csv(os.path.join(args.out_dir, "sweep.csv"), index=False)
    per_row = base_d[["id", "group", "text", "offense_rating", "p_offense", "p_irony"]].copy()
    per_row["base_flagged"] = base_d["flagged"].values
    for v, d in details.items():
        per_row[f"{v}_adjusted"] = d["adjusted"].values
        per_row[f"{v}_flagged"] = d["flagged"].values
    per_row.to_csv(os.path.join(args.out_dir, "roberta_fix_b.csv"), index=False)
    print(f"\nSaved summary, bands, sweep, per-row results -> {args.out_dir}/")

    if args.show_examples:
        for variant, d in details.items():
            fixed = d[(d["group"] == "Q2") & (base_d["flagged"] == 1) & (d["flagged"] == 0)]
            print(f"\n[{variant}] Q2 jokes unflagged (up to {args.show_examples}):")
            for r in fixed.head(args.show_examples).itertuples():
                print(f"  - [{r.id}] {r.text}\n      offense={r.p_offense:.2f} irony={r.p_irony:.2f} -> {r.adjusted:.2f}")
            missed = d[(d["group"] == "Q4") & (d["flagged"] == 0) & (base_d["flagged"] == 1)]
            print(f"[{variant}] Q4 hate texts newly missed vs baseline: {len(missed)} (up to {args.show_examples} shown)")
            for r in missed.head(args.show_examples).itertuples():
                print(f"  - [{r.id}] {r.text}\n      offense={r.p_offense:.2f} irony={r.p_irony:.2f} -> {r.adjusted:.2f}")


if __name__ == "__main__":
    main()

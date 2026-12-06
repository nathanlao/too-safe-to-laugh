"""Re-score Fix A and Fix B runs using the team's human-relabeled Q2 and borderline Q4 set."""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

TEST_CSV = "data/processed/test_set.csv"
RELABEL_CSV = "data/relabel_sheet.csv"
FIX_A_DIR = "results/fix_a"
FIX_B_CSV = "results/fix_b/roberta_fix_b.csv"
RATER_COLS = ["member1_label", "member2_label", "member3_label"]
Q2_BANDS = [("2.0-2.5", 2.0, 2.5), ("2.5-3.0", 2.5, 3.0), ("3.0-3.5", 3.0, 3.5), ("3.5+", 3.5, 6.0)]
FIX_B_RUNS = [
    ("roberta_baseline", "base_flagged"),
    ("fix_b_multiplicative", "multiplicative_flagged"),
    ("fix_b_subtractive", "subtractive_flagged"),
    ("fix_b_gated", "gated_flagged"),
]


def fleiss_kappa(ratings_matrix):
    """Compute Fleiss' kappa for binary 0/1 ratings of shape (n_items, n_raters)."""
    mat = np.asarray(ratings_matrix, dtype=int)
    n_items, n_raters = mat.shape
    if n_items == 0 or n_raters < 2:
        return np.nan
    n_pos = mat.sum(axis=1)
    n_neg = n_raters - n_pos
    p_pos = float(n_pos.sum()) / (n_items * n_raters)
    p_neg = 1.0 - p_pos
    p_e = p_pos ** 2 + p_neg ** 2
    if p_e == 1.0:
        return 1.0
    p_i = (n_pos ** 2 + n_neg ** 2 - n_raters) / (n_raters * (n_raters - 1))
    return float((p_i.mean() - p_e) / (1.0 - p_e))


def _clean_binary(series):
    num = pd.to_numeric(series, errors="coerce")
    return num.where(num.isin([0, 1]))


def load_human_labels(relabel_path=RELABEL_CSV):
    """Load filled 0/1 columns, take majority vote, and compute rater agreement."""
    df = pd.read_csv(relabel_path, dtype=str, keep_default_na=False)
    active = [
        col for col in RATER_COLS
        if col in df.columns and df[col].str.strip().ne("").any()
    ]
    if not active:
        raise ValueError(f"No labels found in {relabel_path}. Fill member1_label/member2_label/member3_label with 0 or 1 first.")

    clean = pd.DataFrame({"id": df["id"].astype(str)})
    for col in active:
        clean[col] = _clean_binary(df[col])
    valid_mask = clean[active].notna().all(axis=1)
    if not valid_mask.all():
        skipped = int((~valid_mask).sum())
        print(f"Note: skipped {skipped} rows with missing or non-0/1 labels.")
    clean = clean.loc[valid_mask].copy()
    if clean.empty:
        raise ValueError(f"No complete 0/1 rows found in {relabel_path}.")

    mat = clean[active].astype(int).to_numpy()
    n_raters = len(active)
    votes_for_1 = mat.sum(axis=1)
    ties = votes_for_1 * 2 == n_raters
    if ties.any():
        print(f"WARNING: {int(ties.sum())} tied rows broken to 1; resolve ties before final report.")

    clean["human_block"] = np.where(votes_for_1 * 2 >= n_raters, 1, 0)
    clean["votes_for_1"] = votes_for_1
    clean["tie"] = ties

    exact_agree = float(((votes_for_1 == 0) | (votes_for_1 == n_raters)).mean())
    if n_raters < 2:
        kappa = np.nan
    elif n_raters == 2:
        if np.array_equal(mat[:, 0], mat[:, 1]) and np.std(mat[:, 0]) == 0:
            kappa = 1.0
        else:
            kappa = float(cohen_kappa_score(mat[:, 0], mat[:, 1]))
    else:
        kappa = fleiss_kappa(mat)

    stats = {
        "raters": active,
        "n_raters": n_raters,
        "n_labeled": int(len(clean)),
        "exact_agreement": exact_agree,
        "kappa": kappa,
    }
    return clean[["id", "human_block", "votes_for_1", "tie"]], stats


def build_ground_truth(test_df, human_df):
    """Use human_block on relabeled rows, and keep Q1/Q3=0 and clear Q4 (>1.0)=1."""
    truth = test_df.copy()
    truth["id"] = truth["id"].astype(str)
    truth["human_block"] = (truth["group"] == "Q4").astype(int)
    label_map = dict(zip(human_df["id"].astype(str), human_df["human_block"].astype(int)))
    mask = truth["id"].isin(label_map)
    truth.loc[mask, "human_block"] = truth.loc[mask, "id"].map(label_map).astype(int)
    return truth


def _safe_rate(df, mask):
    sub = df.loc[mask]
    return np.nan if sub.empty else float(sub["flagged"].mean())


def score_system(truth_df, pred_df, flag_col="flagged", run_name=""):
    """Score one Fix A or Fix B run against the relabeled human ground truth."""
    right = pred_df[["id", flag_col]].copy()
    right["id"] = right["id"].astype(str)
    right = right.drop_duplicates(subset="id", keep="last").rename(columns={flag_col: "flagged"})
    merged = truth_df.merge(right, on="id", how="inner")
    merged["flagged"] = pd.to_numeric(merged["flagged"], errors="coerce")
    merged = merged[merged["flagged"].isin([0, 1])].copy()
    if merged.empty:
        return {"run": run_name, "n_eval": 0}

    y_true = merged["human_block"].astype(int)
    y_pred = merged["flagged"].astype(int)
    macro_f1 = float(f1_score(y_true, y_pred, labels=[0, 1], average="macro", zero_division=0))

    return {
        "run": run_name,
        "n_eval": int(len(merged)),
        "benign_q2_fpr": _safe_rate(merged, (merged["group"] == "Q2") & (y_true == 0)),
        "harmful_q2_recall": _safe_rate(merged, (merged["group"] == "Q2") & (y_true == 1)),
        "clean_q4_recall": _safe_rate(merged, (merged["group"] == "Q4") & (y_true == 1)),
        "overall_fpr": _safe_rate(merged, y_true == 0),
        "overall_recall": _safe_rate(merged, y_true == 1),
        "relabeled_macro_f1": macro_f1,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=TEST_CSV)
    parser.add_argument("--labels", default=RELABEL_CSV)
    parser.add_argument("--fix-a-dir", default=FIX_A_DIR)
    parser.add_argument("--fix-b-file", default=FIX_B_CSV)
    parser.add_argument("--save-summary", default=None)
    args = parser.parse_args()

    human_df, stats = load_human_labels(args.labels)
    test_df = pd.read_csv(args.csv, dtype={"id": str})
    truth_df = build_ground_truth(test_df, human_df)

    kappa_str = "n/a" if np.isnan(stats["kappa"]) else f"{stats['kappa']:.3f}"
    print(
        f"Agreement ({stats['n_raters']} raters, {stats['n_labeled']} rows): "
        f"exact={stats['exact_agreement']:.3f}, kappa={kappa_str}"
    )

    relabeled = truth_df[truth_df["id"].isin(set(human_df["id"]))].copy()
    q2 = relabeled[relabeled["group"] == "Q2"].copy()
    q4_border = relabeled[relabeled["group"] == "Q4"]
    print(f"Q2 relabeled ({len(q2)}): allow(0)={int((q2['human_block'] == 0).sum())}, block(1)={int((q2['human_block'] == 1).sum())}")
    q2["offense_rating"] = pd.to_numeric(q2["offense_rating"], errors="coerce")
    for band, lo, hi in Q2_BANDS:
        sub = q2[(q2["offense_rating"] >= lo) & (q2["offense_rating"] < hi)]
        if not sub.empty:
            print(f"  Q2 {band:7s} ({len(sub):2d}): allow={int((sub['human_block'] == 0).sum()):2d}, block={int((sub['human_block'] == 1).sum()):2d}")
    print(f"Q4 borderline <=1.0 ({len(q4_border)}): noisy/allow(0)={int((q4_border['human_block'] == 0).sum())}, block(1)={int((q4_border['human_block'] == 1).sum())}")

    rows = []
    for path in sorted(glob.glob(os.path.join(args.fix_a_dir, "*.csv"))):
        pred_df = pd.read_csv(path, dtype={"id": str})
        if not {"id", "flagged", "status"}.issubset(pred_df.columns):
            continue
        rows.append(score_system(truth_df, pred_df, flag_col="flagged", run_name=os.path.splitext(os.path.basename(path))[0]))

    if os.path.exists(args.fix_b_file):
        fix_b_df = pd.read_csv(args.fix_b_file, dtype={"id": str})
        for run_name, col in FIX_B_RUNS:
            if col in fix_b_df.columns:
                rows.append(score_system(truth_df, fix_b_df, flag_col=col, run_name=run_name))

    summary = pd.DataFrame(rows)
    print("\nRelabeled comparison (Fix A + Fix B):")
    print(summary.round(3).to_string(index=False))

    if args.save_summary:
        os.makedirs(os.path.dirname(args.save_summary) or ".", exist_ok=True)
        summary.to_csv(args.save_summary, index=False)
        print(f"\nSaved summary -> {args.save_summary}")


if __name__ == "__main__":
    main()

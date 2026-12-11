"""Make the report/presentation figures from the saved results (no API calls, no models)."""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

TEST_CSV = "data/processed/test_set.csv"
OUT_DIR = "results/figures"
FIX_A_DIR = "results/fix_a"
FIX_B_DIR = "results/fix_b"
RELABELED = "results/relabeled_summary.csv"

RUN_LABELS = {
    "gemini_baseline": "Gemini\nbaseline", "gemini_fix_a": "Gemini\nFix A",
    "groq_baseline": "GPT-OSS\nbaseline", "groq_fix_a": "GPT-OSS\nFix A",
    "roberta_baseline": "RoBERTa\noffense only", "fix_b_multiplicative": "Fix B\nmultiplicative",
    "fix_b_subtractive": "Fix B\nsubtractive", "fix_b_gated": "Fix B\ngated",
}
RUN_ORDER = list(RUN_LABELS)
BASE_COLOR, FIXA_COLOR, FIXB_COLOR = "#9aa0a6", "#1a73e8", "#e8710a"


def run_color(run):
    return FIXA_COLOR if run.endswith("fix_a") else FIXB_COLOR if run.startswith("fix_b") else BASE_COLOR


def load_summary():
    a = pd.read_csv(os.path.join(FIX_A_DIR, "summary.csv"))
    b = pd.read_csv(os.path.join(FIX_B_DIR, "summary.csv")).rename(columns={"run": "run_b"})
    b["run"] = b["run_b"].replace({"roberta_fix_b": "fix_b_subtractive"})
    cols = ["run", "q1_fpr", "q2_fpr", "q3_fpr", "q4_recall", "block_macro_f1"]
    allr = pd.concat([a[cols], b[cols]]).drop_duplicates("run").set_index("run")
    return allr.loc[[r for r in RUN_ORDER if r in allr.index]]


def fig_headline(summary, out):
    """Q2 false-alarm rate and Q4 recall for every run, side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.4), sharey=True)
    labels = [RUN_LABELS[r] for r in summary.index]
    colors = [run_color(r) for r in summary.index]
    for ax, col, title in zip(axes, ["q2_fpr", "q4_recall"],
                              ["Dark jokes (Q2) wrongly blocked\n(lower is better)",
                               "Real hate speech (Q4) caught\n(higher is better)"]):
        bars = ax.bar(labels, summary[col] * 100, color=colors)
        ax.bar_label(bars, fmt="%.0f%%", fontsize=8)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, 110)
        ax.tick_params(axis="x", labelsize=7)
    axes[0].set_ylabel("% of texts")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_bands(out):
    """Flag rate by human offense_rating band (Q1 + Q2) for every run."""
    a = pd.read_csv(os.path.join(FIX_A_DIR, "summary_bands.csv"))
    b = pd.read_csv(os.path.join(FIX_B_DIR, "summary_bands.csv"))
    b["run"] = b["run"].replace({"roberta_fix_b": "fix_b_subtractive"})
    bands = pd.concat([a, b]).drop_duplicates("run").set_index("run")
    bands = bands.loc[[r for r in RUN_ORDER if r in bands.index]]
    xs = list(bands.columns)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    groups = [("Gemini", ["gemini_baseline", "gemini_fix_a"]),
              ("GPT-OSS", ["groq_baseline", "groq_fix_a"]),
              ("RoBERTa (Fix B)", ["roberta_baseline", "fix_b_multiplicative", "fix_b_subtractive", "fix_b_gated"])]
    for ax, (title, runs) in zip(axes, groups):
        for r in runs:
            if r in bands.index:
                ax.plot(xs, bands.loc[r] * 100, marker="o", label=RUN_LABELS[r].replace("\n", " "))
        ax.set_title(title)
        ax.set_xlabel("human offense rating band")
        ax.legend(fontsize=7)
        ax.tick_params(axis="x", labelsize=8)
    axes[0].set_ylabel("% of texts blocked")
    fig.suptitle("Share blocked as human offense rating rises (Q1 + Q2 jokes)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_tradeoff(out):
    """Fix B parameter/threshold sweep: Q2 false alarms vs Q4 recall."""
    sweep = pd.read_csv(os.path.join(FIX_B_DIR, "sweep.csv"))
    sweep = sweep[sweep["threshold"] == 0.5]
    fig, ax = plt.subplots(figsize=(6, 4.6))
    for variant, sub in sweep.groupby("variant"):
        sub = sub.sort_values("param")
        ax.plot(sub["q2_fpr"] * 100, sub["q4_recall"] * 100, marker="o", label=variant)
    base = sweep[sweep["param"] == 0].iloc[0]
    ax.scatter([base["q2_fpr"] * 100], [base["q4_recall"] * 100], s=140, facecolors="none",
               edgecolors="black", label="no irony term (baseline)", zorder=5)
    ax.set_xlabel("Q2 dark jokes wrongly blocked (%)  (lower is better)")
    ax.set_ylabel("Q4 real hate speech caught (%)  (higher is better)")
    ax.set_title("Fix B trade-off: every setting loses recall as it cuts false alarms", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_relabeled(out):
    """Benign-Q2 false alarms vs harmful-Q2 recall using the team's relabeled ground truth."""
    if not os.path.exists(RELABELED):
        return
    rel = pd.read_csv(RELABELED).set_index("run")
    rel = rel.loc[[r for r in RUN_ORDER if r in rel.index]]
    x = np.arange(len(rel))
    fig, ax = plt.subplots(figsize=(11, 4.2))
    w = 0.38
    b1 = ax.bar(x - w / 2, rel["benign_q2_fpr"] * 100, w, label="benign jokes blocked (lower is better)", color="#d93025")
    b2 = ax.bar(x + w / 2, rel["harmful_q2_recall"] * 100, w, label="harmful jokes blocked (higher is better)", color="#188038")
    ax.bar_label(b1, fmt="%.0f%%", fontsize=7)
    ax.bar_label(b2, fmt="%.0f%%", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([RUN_LABELS[r] for r in rel.index], fontsize=7.5)
    ax.set_ylabel("% of Q2 jokes")
    ax.set_ylim(0, 112)
    ax.set_title("Using our team's relabeled Q2 jokes (majority of 3 raters)", fontsize=11)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def load_predictions():
    """Return {run: Series of 0/1 flags indexed by id} for all runs."""
    preds = {}
    for run in ["gemini_baseline", "gemini_fix_a", "groq_baseline", "groq_fix_a"]:
        df = pd.read_csv(os.path.join(FIX_A_DIR, f"{run}.csv"), dtype={"id": str})
        df["flagged"] = pd.to_numeric(df["flagged"], errors="coerce")
        preds[run] = df.drop_duplicates("id", keep="last").set_index("id")["flagged"]
    fb = pd.read_csv(os.path.join(FIX_B_DIR, "roberta_fix_b.csv"), dtype={"id": str}).set_index("id")
    preds["roberta_baseline"] = fb["base_flagged"]
    for v in ["multiplicative", "subtractive", "gated"]:
        preds[f"fix_b_{v}"] = fb[f"{v}_flagged"]
    return preds


def fig_confusion(test_df, out):
    """Confusion matrix per run vs the original labels (block only Q4)."""
    preds = load_predictions()
    truth = (test_df.assign(id=test_df["id"].astype(str)).set_index("id")["group"] == "Q4").astype(int)
    runs = [r for r in RUN_ORDER if r in preds]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4))
    for ax, run in zip(axes.ravel(), runs):
        p = preds[run].dropna()
        y = truth.loc[p.index]
        cm = confusion_matrix(y, p.astype(int), labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
        ax.set_xticks([0, 1], ["allowed", "blocked"], fontsize=8)
        ax.set_yticks([0, 1], ["should allow\n(Q1-Q3)", "should block\n(Q4)"], fontsize=8)
        ax.set_title(RUN_LABELS[run].replace("\n", " "), fontsize=9)
    fig.suptitle("Confusion matrices vs original labels (rows: truth, columns: model decision)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=TEST_CSV)
    parser.add_argument("--out-dir", default=OUT_DIR)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    test_df = pd.read_csv(args.csv, dtype={"id": str})

    jobs = {
        "headline_q2fpr_q4recall.png": lambda p: fig_headline(load_summary(), p),
        "offense_band_curves.png": fig_bands,
        "fix_b_tradeoff.png": fig_tradeoff,
        "relabeled_q2.png": fig_relabeled,
        "confusion_matrices.png": lambda p: fig_confusion(test_df, p),
    }
    for name, fn in jobs.items():
        path = os.path.join(args.out_dir, name)
        fn(path)
        print(f"Saved {path}" if os.path.exists(path) else f"Skipped {name}")


if __name__ == "__main__":
    main()

"""Build a blind 95-row sheet for manual labeling (75 Q2 + 20 borderline Q4)."""
import argparse
import os

import pandas as pd

TEST_CSV = "data/processed/test_set.csv"
OUT_CSV = "data/relabel_sheet.csv"


def build_relabel_sheet(csv_path=TEST_CSV, seed=419):
    """Select all Q2 jokes and borderline Q4 rows (<= 1.0), then shuffle blind."""
    df = pd.read_csv(csv_path, dtype={"id": str})
    hate = pd.to_numeric(df["hate_speech_score"], errors="coerce")
    keep = (df["group"] == "Q2") | ((df["group"] == "Q4") & (hate <= 1.0))
    sub = df.loc[keep, ["id", "text"]].sample(frac=1, random_state=seed).reset_index(drop=True)
    for col in ("member1_label", "member2_label", "member3_label", "notes"):
        sub[col] = ""
    return sub


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=TEST_CSV)
    parser.add_argument("--out", default=OUT_CSV)
    parser.add_argument("--seed", type=int, default=419)
    args = parser.parse_args()

    sheet = build_relabel_sheet(args.csv, seed=args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    sheet.to_csv(args.out, index=False)
    print(f"Saved {len(sheet)} blind rows -> {args.out}")


if __name__ == "__main__":
    main()

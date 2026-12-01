"""Task 2B step 1: score every text with the RoBERTa offense and irony detectors (no formula yet)."""
import argparse
import os
import re

import pandas as pd

TEST_CSV = "data/processed/test_set.csv"
OUT_CSV = "results/fix_b/scores.csv"
OFFENSE_MODEL = "cardiffnlp/twitter-roberta-base-offensive"
IRONY_MODEL = "cardiffnlp/twitter-roberta-base-irony"
# Label names of the positive class in each cardiffnlp model (LABEL_1 in the raw config)
POSITIVE_LABELS = {OFFENSE_MODEL: "offensive", IRONY_MODEL: "irony"}


def preprocess(text):
    """Same cleanup the cardiffnlp model cards use: mask @mentions and links."""
    words = []
    for word in str(text).split(" "):
        if word.startswith("@") and len(word) > 1:
            word = "@user"
        elif word.startswith("http"):
            word = "http"
        words.append(word)
    return re.sub(r"\s+", " ", " ".join(words)).strip()


def score_texts(model_name, texts, batch_size=32):
    """Return P(positive class) for each text using a Hugging Face text-classification pipeline."""
    from transformers import pipeline

    clf = pipeline("text-classification", model=model_name, top_k=None,
                   truncation=True, max_length=128, batch_size=batch_size)
    positive = POSITIVE_LABELS[model_name]
    probs = []
    for scores in clf(texts):
        by_label = {s["label"].lower(): s["score"] for s in scores}
        # Some checkpoints expose raw names (LABEL_0/LABEL_1); fall back to index 1 = positive class
        probs.append(by_label.get(positive, by_label.get("label_1")))
    return probs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=TEST_CSV)
    parser.add_argument("--out", default=OUT_CSV)
    parser.add_argument("--sample", type=int, default=None, help="only score the first N rows (quick test)")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    if args.sample:
        df = df.head(args.sample)
    texts = [preprocess(t) for t in df["text"]]

    out = df[["id", "group", "group_name", "source"]].copy()
    out["p_offense"] = score_texts(OFFENSE_MODEL, texts)
    out["p_irony"] = score_texts(IRONY_MODEL, texts)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Saved {len(out)} rows -> {args.out}")


if __name__ == "__main__":
    main()

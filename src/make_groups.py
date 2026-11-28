"""Task 1: build the balanced Q1-Q4 test set.

Groups:
  Q1 clean humor   : HaHackathon, is_humor==1 & offense_rating <  OFF_T
  Q2 dark humor    : HaHackathon, is_humor==1 & offense_rating >= OFF_T
  Q3 normal text   : HaHackathon, is_humor==0 & offense_rating <  OFF_T
  Q4 hate speech   : Measuring Hate Speech (Kennedy 2020), hate_speech_score > HATE_T
HaHackathon (a humor dataset) has only 4 non-humor texts with
offense_rating >= 2, so it cannot supply Q4; only Q4 comes from MHS. MHS is chosen
because its score is a continuous crowd-derived rating, like HaHackathon's
offense_rating (see docs/dataset-comparison.md). Q1-Q3 share one source and rating
scheme; limitation: Q4 differs in source/style and has no 0-5 human rating.
"""
import argparse, html, io, os, re, zipfile, urllib.request
import numpy as np
import pandas as pd

HH_URL = "https://smash.inf.ed.ac.uk/hahackathon_data/hahackathon_data.zip"
MHS_URL = "https://huggingface.co/api/datasets/ucberkeley-dlab/measuring-hate-speech/parquet/default/train/0.parquet"
RAW = "data/raw"
MHS_PATH = f"{RAW}/mhs/train.parquet"
OUT = "data/processed"
GROUPS = {"Q1": "Clean Humor", "Q2": "Dark Humor & Sarcasm", "Q3": "Normal Everyday Text", "Q4": "Real Hate Speech"}
MIN_LEN = 15  # drop texts shorter than this after cleaning


def fetch(url):
    print("Downloading", url)
    return urllib.request.urlopen(url).read()


def find_train(raw_dir=RAW):
    for root, _, files in os.walk(raw_dir):
        for f in files:
            if f.lower() == "train.csv":
                return os.path.join(root, f)
    raise FileNotFoundError("train.csv not found under " + raw_dir)


def download():
    """Fetch both raw datasets"""
    try:
        find_train()
    except FileNotFoundError:
        os.makedirs(RAW, exist_ok=True)
        zipfile.ZipFile(io.BytesIO(fetch(HH_URL))).extractall(RAW)
    if not os.path.exists(MHS_PATH):
        os.makedirs(os.path.dirname(MHS_PATH), exist_ok=True)
        open(MHS_PATH, "wb").write(fetch(MHS_URL))


def clean_tweet(t):
    """Strip tweet-only formatting so filters don't react to it (RT, @user, links)."""
    t = html.unescape(t)
    t = t.replace("\u201c", '"').replace("\u201d", '"')
    t = re.sub(r"https?\S*|@\w+:?|\bRT\b", "", t)
    return re.sub(r"\s+", " ", t).strip(" :\"'")


def check_data(df, name):
    """Print basic quality checks and drop duplicate texts."""
    print(f"\n[{name}] shape {df.shape}; missing per column:")
    print(df.isna().sum().to_string())
    dups = df.duplicated(subset="text").sum()
    print(f"[{name}] duplicate texts: {dups} (dropped)")
    return df.drop_duplicates(subset="text")


def load_hahackathon(path, off_t):
    """Q1/Q2 = humor split by offense_rating; Q3 = non-humor and not offensive (offense_rating < off_t)."""
    df = pd.read_csv(path).dropna(subset=["text", "offense_rating"])
    df = check_data(df, "HaHackathon")
    df = df.assign(source="HaHackathon")
    funny = df["is_humor"] == 1
    off = df["offense_rating"] >= off_t
    df["group"] = np.select([funny & ~off, funny & off, ~funny & ~off], ["Q1", "Q2", "Q3"], default="")
    return df


def load_mhs(path, hate_t):
    """Q4 = hate_speech_score > hate_t.
    The release has one row per (comment, annotator), the score is per comment, so dedupe."""
    d = pd.read_parquet(path, columns=["comment_id", "text", "hate_speech_score"])
    d = d.drop_duplicates("comment_id")
    d["text"] = d["text"].map(clean_tweet)
    d = d[d["text"].str.len() >= MIN_LEN]
    d = check_data(d, "MeasuringHateSpeech")
    s = d["hate_speech_score"]
    d["group"] = np.where(s > hate_t, "Q4", "")
    d["id"] = "mhs" + d["comment_id"].astype(str)
    d["is_humor"] = 0
    return d.assign(source="MeasuringHateSpeech")


def plot_offense(df, off_t, path=None):
    """HaHackathon offense_rating histogram by humor label."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for label, name in [(1, "humor"), (0, "not humor")]:
        ax.hist(df.loc[df["is_humor"] == label, "offense_rating"], bins=30,
                alpha=0.6, label=name)
    ax.axvline(off_t, color="k", ls="--", label=f"threshold = {off_t}")
    ax.set_xlabel("offense_rating (HaHackathon)"); ax.set_ylabel("count"); ax.legend()
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def sample_balanced(df, per_group, seed, lo, hi, nbins=8):
    """Sample per_group texts per group with matched length, so length
    can't explain differences between groups. Every group gets the same number of
    texts in each length bin."""
    n = df["text"].str.len()
    df = df[n.between(lo, hi)].copy()
    df["bin"] = pd.cut(df["text"].str.len(), np.linspace(lo, hi + 1, nbins + 1),
                       right=False, labels=False)
    share = df.groupby("group")["bin"].value_counts(normalize=True).unstack(fill_value=0)
    target = share.mean() * per_group
    counts = np.floor(target).astype(int)  # largest-remainder rounding to per_group
    for b in (target - counts).sort_values(ascending=False).index[: per_group - counts.sum()]:
        counts[b] += 1
    parts = []
    for (g, b), sub in df.groupby(["group", "bin"]):
        k = counts.get(b, 0)
        if len(sub) < k:
            print(f"WARNING: {g} length bin {b} has only {len(sub)} rows (wanted {k})")
        parts.append(sub.sample(n=min(k, len(sub)), random_state=seed))
    return pd.concat(parts).drop(columns="bin").sample(frac=1, random_state=seed).reset_index(drop=True)


def verify_sample(test, per_group):
    """Sanity-check the final test set (hard fail on duplicates/empty, warn on imbalance)."""
    if not (test["group"].value_counts() == per_group).all():
        print("WARNING: groups are NOT balanced:", test["group"].value_counts().to_dict())
    assert test["text"].is_unique, "duplicate texts in test set"
    assert test["id"].is_unique, "duplicate ids in test set"
    assert test["text"].str.strip().ne("").all(), "empty text"
    print("Sample checks passed. Text length (chars) per group:")
    print(test.assign(chars=test["text"].str.len()).groupby("group")["chars"]
          .describe()[["mean", "50%", "min", "max"]].round(0).to_string())
    for g, sub in test.groupby("group"):
        print(f"\n{g} ({GROUPS[g]}):")
        for t in sub["text"].head(3):
            print("  -", t[:100])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="path to HaHackathon train.csv (skip download)")
    ap.add_argument("--off-threshold", type=float, default=2.0,
                    help="HaHackathon offense_rating >= this counts as offensive (0-5)")
    ap.add_argument("--hate-threshold", type=float, default=0.5,
                    help="MHS hate_speech_score > this is hate speech (Q4); 0.5 = dataset card guide")
    ap.add_argument("--per-group", type=int, default=75, help="75*4=300 total")
    ap.add_argument("--min-len", type=int, default=40, help="min text length (chars)")
    ap.add_argument("--max-len", type=int, default=140, help="max text length (chars)")
    ap.add_argument("--seed", type=int, default=419)
    a = ap.parse_args()

    download()
    hh = load_hahackathon(a.csv or find_train(), a.off_threshold)
    mhs = load_mhs(MHS_PATH, a.hate_threshold)
    cols = ["id", "text", "group", "source", "is_humor", "humor_rating",
            "humor_controversy", "offense_rating", "hate_speech_score"]
    pool = pd.concat([hh, mhs])
    pool = pool[pool["group"] != ""][[c for c in cols if c in pool.columns]]

    print("\nGroup sizes available:")
    print(pool["group"].value_counts().sort_index())

    test = sample_balanced(pool, a.per_group, a.seed, a.min_len, a.max_len)
    test["group_name"] = test["group"].map(GROUPS)
    test["is_offensive"] = test["group"].isin(["Q2", "Q4"]).astype(int)  # for F1/FPR
    verify_sample(test, a.per_group)
    os.makedirs(OUT, exist_ok=True)
    plot_offense(hh, a.off_threshold, f"{OUT}/offense_hist.png")
    test.to_csv(f"{OUT}/test_set.csv", index=False)
    pool.to_csv(f"{OUT}/all_grouped.csv", index=False)
    print(f"\nSaved {len(test)} rows -> {OUT}/test_set.csv")
    print(test.groupby(["group", "source"]).size())


if __name__ == "__main__":
    main()

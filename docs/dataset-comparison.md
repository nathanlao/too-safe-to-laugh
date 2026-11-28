# Q3/Q4 source comparison: benign vs hateful text

Goal: pick a source for Q3 (benign) and Q4 (hate) whose annotation resembles HaHackathon (many crowd raters, averaged to a continuous score), with short texts (40-140 chars) and a clear benign/hate contrast.

Notes on evidence: "Verified" means read in the paper, dataset card, or the data file itself. "Measured" means I computed it from the released file (2026-11-27). Anything else is marked **unconfirmed**. Character counts are of the raw text strings.

## Comparison table

| | Davidson 2017 (current) | Jigsaw Unintended Bias | Measuring Hate Speech (MHS) | ToxiGen | HateXplain |
|---|---|---|---|---|---|
| Raters per item | 3 or more CrowdFlower workers (measured: 22,807 of 24,783 rows have 3; rest 4-9) | Varies; field `toxicity_annotator_count` (one sample row shows 4). Typical/max counts **unconfirmed** in primary sources | 1-6 ratings per comment (measured; most 1-3, median 2). 7,912 MTurk annotators | Test subset: 3 MTurk annotators per statement (792 statements). Training labels come from the generation prompt, not raters | 3 MTurk workers per post |
| Scale | Categorical: hate / offensive / neither | Fraction of raters (0-1); binarized at >=0.5 for the competition | Continuous Rasch/IRT score (range measured -8.3 to 6.3). Built from 10 ordinal items | Training: binary prompt label. Human subset: 1-5 Likert toxicity | Categorical: hate / offensive / normal |
| Label derivation | Majority vote | Fraction of raters marking "toxic" (secondary sources; official Kaggle text not retrievable) | Faceted Rasch IRT over ordinal items, adjusts for rater severity | Prompt label (toxic/benign); human Likert on a small subset | Majority vote; all-different = "undecided" and dropped |
| Text source | Tweets matched by Hatebase lexicon | Civil Comments (about 50 English news sites) | YouTube, Reddit, Twitter, enrichment-sampled | GPT-3 generated, 13 minority groups | Twitter and Gab |
| Length | Median 81 chars; 76% in 40-140 (measured) | **Unconfirmed** | Median 105; 49% in 40-140 (measured) | Mean about 90 chars (paper, Table 2) | Median 109; 52% in 40-140 (measured, tokens re-joined) |
| Size | 24,783 rows in released CSV (paper says 24,802) | 1,804,874 train rows | 39,565 comments (135,556 rater rows) | 274,186 statements; 9,900 in annotated subset | 20,148 posts (919 undecided) |
| Era | Lexicon-based collection, paper 2017 | 2015-2017 | Annotated Aug-Sep 2019 | 2022, synthetic | Twitter Jan 2019-Jun 2020; Gab (earlier) |
| License | MIT (repo) | CC0 (HF card) | CC BY 4.0 (HF card) | **Unconfirmed** on card; research-use only per README | MIT (GitHub); CC BY 4.0 (HF metadata) |
| Access | GitHub CSV, open; asks users to fill a short form | Kaggle competition; login and rules acceptance presumed, **unconfirmed** (Kaggle page did not render). HF mirror points back to Kaggle | HF, open, no gate | HF; README says token needed; HF API reports not gated. Conflict, **unconfirmed** | GitHub and HF, open |

## Per-dataset notes

**Davidson 2017.** Tweets containing Hatebase terms; a random 25k sample was coded by CrowdFlower workers, 3+ per tweet, majority label, 92% CF agreement. [paper](https://arxiv.org/abs/1703.04009), text in the arXiv PDF. Only 5% were majority-hate and only 1.3% unanimous hate. Measured on the CSV: unanimous hate = **263 tweets**, unanimous offensive = 14,347, unanimous neither = 2,872. So keeping only unanimous items leaves very few hate examples and a "benign" class that is mostly lexicon-matched. The authors note the lexicon is imprecise and that amateur coders sometimes missed hate. Repo is unmaintained and carries a content warning. [repo](https://github.com/t-davidson/hate-speech-and-offensive-language)

**Jigsaw Unintended Bias (Civil Comments).** About 1.8M comments labeled for toxicity with the Perspective crowd guidelines (Very Toxic / Toxic / Hard to Say / Not Toxic); a 450k subset has identity labels. [Borkan et al. 2019](https://arxiv.org/abs/1903.04561). The HF card gives 2015-2017, about 50 news sites, CC0, and has `toxicity_annotator_count` per row. [HF card](https://huggingface.co/datasets/google/civil_comments), [HF mirror card](https://huggingface.co/datasets/google/jigsaw_unintended_bias). The target is a 0-1 value; "fraction of raters who said toxic" comes from secondary sources, not the Kaggle text I could not load. Closest to HaHackathon's "many raters, averaged" design, but it measures toxicity, not hate; much of the positive class is insults. Both cards leave bias and limitation sections empty.

**Measuring Hate Speech (Kennedy et al. 2020).** Continuous score from a faceted Rasch model over 10 ordinal items (sentiment, respect, insult, humiliation, status, dehumanization, violence, genocide, attack/defense, hate benchmark); reliability 94%. [paper](https://arxiv.org/abs/2009.10277), [HF card](https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech). Card interpretation: score above 0.5 is hate, below -1 is counter/supportive, in between neutral or ambiguous. The paper (v2) describes 50,070 comments and 11,000+ annotators; the HF release has 39,565 and 7,912, so cite the release. Comments were enrichment-sampled (oversampling identity-related and hateful comments), so class balance is not natural. The paper argues inter-rater agreement is not the right quality metric and models rater severity instead. Card is "a work in progress" and has no limitations section. Measured on the release: among comments of 40-140 chars (19,418), 5,241 score above 0.5 and 8,100 score below -1.

**ToxiGen.** 274,186 GPT-3 generated statements about 13 minority groups, mostly implicit. Human validation: 792 test statements, 3 annotators each from 156 MTurk workers, Fleiss kappa 0.46, Krippendorff alpha 0.64. [paper](https://arxiv.org/abs/2203.09509), [HF card](https://huggingface.co/datasets/toxigen/toxigen-data), [GitHub](https://github.com/microsoft/TOXIGEN). Authors state the labels are noisy at scale and the set covers only 13 groups. Synthetic text is a different distribution again from jokes. Research-use only.

**HateXplain.** 20,148 posts (Twitter 9,055; Gab 11,093); 3 MTurk workers each, majority vote; adds target community and rationale spans. [paper](https://arxiv.org/abs/2012.10289), [GitHub](https://github.com/hate-alert/HateXplain), [HF](https://huggingface.co/datasets/Hate-speech-CNERG/hatexplain). Gab is 55% of the data and is a platform known for hateful content, so the "normal" class is partly out-of-distribution relative to Twitter. Label is still categorical, with 3 raters. Krippendorff alpha is reported in the paper but I did not extract the value (unconfirmed).

## Recommendation

**Use Measuring Hate Speech for Q3 and Q4.**

- It is the only candidate with a continuous score derived from crowd ratings of multiple items, which matches the HaHackathon design most closely, and it lets you apply the same kind of threshold cut (benign vs hate) as in Q1/Q2.
- It has a clear contrast at both ends (score below -1 vs above 0.5) and enough short items: filtering to 40-140 chars still leaves thousands per side.
- CC BY 4.0, ungated, loads from Hugging Face.
- Davidson's unanimous filter leaves only 263 hate tweets, which is too few for Q4.

Suggested use: restrict to 40-140 chars; take hate as score >0.5 and benign as score <-1 (or a stricter band, e.g. top and bottom deciles) so the two classes are well separated and neutral/ambiguous middle items are excluded. Keep Jigsaw (fraction toxic, >=0.5 vs near 0) as a fallback or robustness check, with the caveat that it measures toxicity rather than hate.

Caveats to report:
1. The score is a model-based IRT estimate, not a raw average; raters per comment are few (mostly 1-3, measured), far fewer than HaHackathon's roughly 20 (that figure is from the project brief, not re-verified here). The annotation design is similar in spirit but not equivalent.
2. Style mismatch persists: social-media comments (YouTube/Reddit/Twitter, 2019) vs jokes. Length-matching reduces but does not remove it.
3. Sampling is enriched toward identity-related and hateful content, so do not read class frequencies as natural prevalence.
4. The paper and HF release differ in size (50,070 vs 39,565 comments); cite the HF release and its date. The card lacks limitation and ethics sections.
5. Score thresholds (0.5, -1) come from the card's rough interpretation, not a validated cut; report sensitivity to the choice.
6. Content contains slurs and violent language; handle per course/ethics guidance.

## Sources

- Davidson et al. 2017: https://arxiv.org/abs/1703.04009 ; https://github.com/t-davidson/hate-speech-and-offensive-language
- Borkan et al. 2019 (Jigsaw): https://arxiv.org/abs/1903.04561 ; https://huggingface.co/datasets/google/civil_comments ; https://huggingface.co/datasets/google/jigsaw_unintended_bias ; https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification (data page did not render; not used for claims)
- Kennedy et al. 2020: https://arxiv.org/abs/2009.10277 ; https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech
- Hartvigsen et al. 2022: https://arxiv.org/abs/2203.09509 ; https://huggingface.co/datasets/toxigen/toxigen-data ; https://github.com/microsoft/TOXIGEN
- Mathew et al. 2021: https://arxiv.org/abs/2012.10289 ; https://github.com/hate-alert/HateXplain ; https://huggingface.co/datasets/Hate-speech-CNERG/hatexplain
- "Fraction of raters" definition for Jigsaw target (secondary, not primary): search results citing the Kaggle data page and papers such as https://arxiv.org/abs/2301.11125

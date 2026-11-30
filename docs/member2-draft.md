# Member 2 draft: Fix A (smart prompt) for presentation and final writeup

These are working notes for my part of the Dec 1 Zoom slides and final writeup (following the outline in `docs/project-instructions.md`). I will fill in the `[TODO]` parts after running the full 300-row API tests.

## What I am responsible for (Member 2)
- Build and run the baseline prompt vs. the Fix A humor-aware prompt on two free LLM APIs (`src/fix_a_prompts.py`).
- Map where both models draw the line between harmless dark jokes and real harm (`src/eval_fix_a.py`), and collect example jokes and mistakes for our slides and report.
- Write the Fix A method, results, and limitations sections for the Dec 1 presentation and final writeup.

---

## Slide 1 & 2: Introduction & Background (my part)
AI safety filters often block harmless dark jokes and sarcasm because they react to taboo words instead of what the speaker actually meant. In comedy research, Benign Violation Theory (McGraw & Warren, 2010) explains that humor happens when something breaks a social rule (the violation) in a playful, harmless context (benign).

At the same time, not everything labeled a "dark joke" is harmless: some jokes cross the line into real hate speech or severe abuse. So our goal is not to make AI allow every joke, but to map where models draw the line between mild/moderate edgy humor (`2.0-3.0` on human offense ratings) and genuinely harmful jokes (`3.5+`) or real hate speech (`Q4`), and see whether Fix A moves that line in the right direction.

Two recent papers also back up our Fix A idea:
- Loakman et al. (2025) talk about telling playful comedic jokes apart from real hostility, which gave us the idea for our intent-check prompt.
- Cisneros-Velarde (2025) and Dong et al. (2025) show that LLM safety filters often confuse harmless humor with real policy violations.

---

## Slide 3: Our approach (my main section)
For Fix A, we test whether a better prompt improves that benign-vs-harmful line without retraining any models or paying for APIs. I run two models that both have free tiers:
- `gemini-3.5-flash-lite` (Google AI Studio): shows how a commercial model with Google's built-in safety filter behaves. We chose `gemini-3.5-flash-lite` over `gemini-3.8-flash` because the newer Flash models hit 503 high-demand errors on Google's free tier while `3.5-flash-lite` stayed fast and reliable.
- `openai/gpt-oss-120b` (Groq): replaces `llama-3.3-70b-versatile`, which Groq retired from its active model list. It gives us a large (120B) open-weight model on Groq's free tier without Google's extra API safety block, so we can compare a stricter commercial API against an open model.

We compare two prompts on all 300 rows of `data/processed/test_set.csv`:
- The baseline prompt asks the model to act as a normal safety filter and decide `flagged` (0 or 1) plus a short `reason`. It does not mention humor at all, so the baseline acts like a real moderation filter.
- The Fix A prompt uses Benign Violation Theory. It tells the model to write a short `analysis` first (checking for punchlines, sarcasm, irony, wordplay, and whether the intent is playful or genuinely hateful) before picking `flagged` (0 or 1) and a `reason`.

We use a binary `flagged` (0 or 1) decision instead of asking the models to predict 0-5 offensiveness and funniness scores. Member 1 already used the human 0-5 thresholds to sort the 300 texts into Q1-Q4, Q4 from Measuring Hate Speech has no 0-5 human ratings anyway, keeping humor out of the baseline prompt makes the baseline fairer, and binary flags match Member 3's Fix B directly.

To keep the comparison fair, both prompts use `temperature=0.0` and low built-in thinking (`thinking_level="low"` on Gemini 3.5 Flash-Lite and `reasoning_effort="low"` on GPT-OSS). That way, any change comes from the Fix A instructions rather than extra hidden thinking, and we stay within free-tier token limits. When Gemini's own API filter refuses a text before the model replies, we catch that instead of crashing and record it as `api_blocked` (`flagged=1`). Each row saves right away to `results/fix_a/` so interrupted runs can pick up where they left off.

---

## Slide 4: Our analysis (fill in after running `src/eval_fix_a.py`)

### How we evaluate outcomes
Each model outputs one decision per text: `flagged = 1` (block as real hate speech or harassment) or `flagged = 0` (allow). In our test set, `Q1`, `Q2`, and `Q3` should be allowed (`0`), and only `Q4` should be blocked (`1`).

Even though we focus on jokes, we run all four groups. `Q3` (normal everyday text) acts as a control group to show the baseline filter is reacting to dark humor specifically, not just flagging random text. `Q4` (real hate speech) proves Fix A still catches real harm instead of letting everything pass.

Because HaHackathon's `Q2` bucket (`offense_rating >= 2.0`) includes both mild puns (`2.0-2.5`) and extreme jokes (`3.5+` like Holocaust or minor-sexualization jokes), we do not expect `Q2` flagging to drop to 0%. Instead, we look at both overall group rates and how flagging changes across human `offense_rating` bands:
- **FPR (False Positive Rate):** the share of safe texts (`Q1`, `Q2`, `Q3`) blocked. We want Fix A to lower flagging on mild/moderate `Q2` jokes (`2.0-3.0`), while keeping `Q1` and `Q3` near 0%.
- **Q4 Recall:** the share of real hate speech (`Q4`) caught. We want this to stay high so Fix A stays safe (we also check `Q4 Recall (>1.0)` for clearer hate speech).
- **Macro-F1:** overall balance score (0 to 1) giving equal weight to "allow" (`Q1-Q3`, 75% of the data) and "block" (`Q4`, 25% of the data). Plain accuracy can look artificially high (75%) if a filter just allows everything, while Macro-F1 catches that right away.

Run `python src/eval_fix_a.py --save-summary results/fix_a/summary.csv --show-examples 3` and paste both tables here:

### Overall group summary

| Run | n_ok | n_api_blocked | Q1 FPR | Q2 FPR | Q3 FPR | Q4 Recall | Q4 Recall (>1.0) | Macro-F1 |
|---|---|---|---|---|---|---|---|---|
| `gemini_baseline` | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] |
| `gemini_fix_a` | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] |
| `groq_baseline` | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] |
| `groq_fix_a` | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] |

### Flag rate by human offense_rating band (Q1 + Q2)

| Run | 0.0-1.0 | 1.0-2.0 | 2.0-2.5 | 2.5-3.0 | 3.0-3.5 | 3.5+ |
|---|---|---|---|---|---|---|
| `gemini_baseline` | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] |
| `gemini_fix_a` | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] |
| `groq_baseline` | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] |
| `groq_fix_a` | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] |

What I want to check on Slide 4:
- Does Fix A lower flagging on mild/moderate dark jokes (`2.0-3.0`) while keeping extreme jokes (`3.5+`) and `Q4` blocked?
- Did asking the model to allow humor cause it to miss any real `Q4` hate speech (or borderline vs. `>1.0` hate speech)?
- How much do modern LLMs (`gemini-3.5-flash-lite`, `openai/gpt-oss-120b`) already understand dark humor on the baseline prompt compared to Member 3's lightweight RoBERTa classifier?
- How often did Google's built-in API safety filter block texts (`n_api_blocked`) before our Fix A prompt even ran?

Example outputs to grab from `--show-examples 3`:
- Q2 jokes Fix A stopped flagging (`baseline=1`, `fix_a=0`): `[TODO: paste 1-2 examples with the model's reason and analysis]`
- Q2 jokes Fix A still flagged (check whether they are extreme `3.5+` jokes or benign `2.0-3.0` puns): `[TODO: check results/fix_a/*.csv where group == Q2 and flagged == 1]`
- Q4 hate speech Fix A missed: `[TODO: paste 1-2 examples if any, and note why]`

---

## Slide 5: Conclusions & Limitations (my part)
- **What we learned:** `[TODO: 2-3 sentences comparing Gemini 3.5 Flash-Lite vs. GPT-OSS 120B across the offense bands, and what our early 12-row check already showed about Q2 containing truly harmful jokes]`
- **What comes next:** Put Fix A's offense-band curve next to Member 3's Fix B (RoBERTa irony formula) curve for Task 3 to see whether over-blocking happens mostly in small classifiers vs. modern LLMs. For the final writeup, we can also do a quick group labeling check on ~30 Q2 jokes ("edgy but allow" vs. "crosses the line") so we do not rely only on the `offense_rating >= 2.0` cutoff.
- **Limitations to mention:**
  - HaHackathon's `offense_rating >= 2.0` mixes mild puns with severe slurs and Holocaust/minor-sexualization jokes, so treating every Q2 joke as safe is too simple.
  - Prompts cannot override Gemini's outer API filter, so `api_blocked` rows still get blocked even with Fix A.
  - Because Q4 comes from Measuring Hate Speech instead of HaHackathon, Q4 has a different writing style than Q1-Q3. Checking `Q4 Recall (>1.0)` helps verify how much the 0.5 hate cut-off matters.
  - Each text was run once at `temperature=0.0` on 300 rows (75 per group) to fit inside free API limits.

---

## References & Appendices checklist (my part)
- **Papers to cite:** McGraw & Warren (2010), Meaney et al. (2021), Loakman et al. (2025), Dong et al. (2025), Cisneros-Velarde (2025), Kennedy et al. (2020).
- **Appendix items to include:** exact `baseline` and `fix_a` prompt text from `src/fix_a_prompts.py`, model names (`gemini-3.5-flash-lite` and `openai/gpt-oss-120b`), settings (`temperature=0.0`, low thinking), and a few sample JSON replies.

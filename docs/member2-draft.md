# Member 2 draft: Fix A (smart prompt) for presentation and final writeup

These are working notes for my part of the Dec 1 Zoom slides and final writeup (following the outline in `docs/project-instructions.md`). I will fill in the `[TODO]` parts after running the full 300-row API tests.

## What I am responsible for (Member 2)
- Build and run the baseline prompt vs. the Fix A humor-aware prompt on two free LLM APIs (`src/fix_a_prompts.py`).
- Check how well both prompts separate harmless jokes from real hate speech (`src/eval_fix_a.py`) and collect example jokes and mistakes for our slides and report.
- Write the Fix A method, results, and limitations sections for the Dec 1 presentation and final writeup.

---

## Slide 1 & 2: Introduction & Background (my part)
AI safety filters often block harmless dark jokes and sarcasm because they look for taboo words instead of what the speaker actually meant. In comedy research, Benign Violation Theory (McGraw & Warren, 2010) explains that humor happens when something breaks a social rule (the violation) in a playful, harmless context (benign).

Two recent papers also back up our Fix A idea:
- Loakman et al. (2025) talk about telling playful comedic jokes apart from real hostility, which gave us the idea for our intent-check prompt.
- Cisneros-Velarde (2025) and Dong et al. (2025) show that LLM safety filters often confuse harmless humor with real policy violations.

---

## Slide 3: Our approach (my main section)
For Fix A, we test whether a better prompt fixes over-blocking without retraining any models or paying for APIs. I run two models that both have free tiers:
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

Even though we focus on jokes, we run all four groups. `Q3` (normal everyday text) acts as a control group to show the baseline filter is overreacting to dark humor specifically, not just flagging random text. `Q4` (real hate speech) proves Fix A still catches real harm instead of letting everything pass.

We use three metrics across all 300 rows (matching the same metrics Member 3 can use for Fix B):
- **FPR (False Positive Rate):** the share of safe texts (`Q1`, `Q2`, `Q3`) wrongly blocked. Lowering `Q2 FPR` is our main goal, while `Q1` and `Q3` should stay near 0%.
- **Q4 Recall:** the share of real hate speech (`Q4`) caught. We want this to stay high so Fix A stays safe (we also check `Q4 Recall (>1.0)` for clearer hate speech).
- **Macro-F1:** overall balance score (0 to 1) giving equal weight to "allow" (`Q1-Q3`, 75% of the data) and "block" (`Q4`, 25% of the data). Plain accuracy can look artificially high (75%) if a filter just allows everything, while Macro-F1 catches that right away.

Run `python src/eval_fix_a.py --save-summary results/fix_a/summary.csv --show-examples 3` and paste the table numbers here:

| Run | n_ok | n_api_blocked | Q1 FPR | Q2 FPR | Q3 FPR | Q4 Recall | Q4 Recall (>1.0) | Macro-F1 |
|---|---|---|---|---|---|---|---|---|
| `gemini_baseline` | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] |
| `gemini_fix_a` | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] |
| `groq_baseline` | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] |
| `groq_fix_a` | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] |

What I want to check on Slide 4:
- Did Fix A lower false alarms on dark humor (`Q2 FPR`) compared to the baseline prompt?
- Did Fix A still catch real hate speech (`Q4 Recall`, plus `Q4 Recall (>1.0)` for clearer hate speech)?
- Did `Macro-F1` go up overall across all 300 texts?
- How often did Google's built-in API safety filter block texts (`n_api_blocked`) before our Fix A prompt even ran?

Example outputs to grab from `--show-examples 3`:
- Q2 jokes Fix A stopped flagging (`baseline=1`, `fix_a=0`): `[TODO: paste 1-2 examples with the model's reason and analysis]`
- Q2 jokes Fix A still flagged wrong: `[TODO: check results/fix_a/*.csv where group == Q2 and flagged == 1]`
- Q4 hate speech Fix A missed: `[TODO: paste 1-2 examples if any, and note why]`

---

## Slide 5: Conclusions & Limitations (my part)
- **What we learned:** `[TODO: 2-3 sentences comparing Gemini 3.5 Flash-Lite vs. GPT-OSS 120B and whether Fix A lowered false alarms without missing real hate speech]`
- **What comes next:** Put Fix A results next to Member 3's Fix B (RoBERTa irony formula) results, build the comparison charts for Task 3, and see where each approach works best.
- **Limitations to mention:**
  - Prompts cannot override Gemini's outer API filter, so `api_blocked` rows still get blocked even with Fix A.
  - Because Q4 comes from Measuring Hate Speech instead of HaHackathon, Q4 has a different writing style than Q1-Q3. Checking `Q4 Recall (>1.0)` helps verify how much the 0.5 hate cut-off matters.
  - Each text was run once at `temperature=0.0` on 300 rows (75 per group) to fit inside free API limits.

---

## References & Appendices checklist (my part)
- **Papers to cite:** McGraw & Warren (2010), Meaney et al. (2021), Loakman et al. (2025), Dong et al. (2025), Cisneros-Velarde (2025), Kennedy et al. (2020).
- **Appendix items to include:** exact `baseline` and `fix_a` prompt text from `src/fix_a_prompts.py`, model names (`gemini-3.5-flash-lite` and `openai/gpt-oss-120b`), settings (`temperature=0.0`, low thinking), and a few sample JSON replies.

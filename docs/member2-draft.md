# Member 2 draft: Fix A (smart prompt) for presentation and final writeup

Working notes for my part of the Dec 1 Zoom slides and final writeup (mapped to `docs/project-instructions.md`). Fill in the `[TODO]` fields once the 300-row API runs finish.

## What I own (Member 2 scope)
- Task 2A: build and run the baseline safety prompt vs. the Fix A intent-aware prompt on two free LLM APIs (`src/fix_a_prompts.py`).
- Evaluate Fix A outputs against human ground truth (`src/eval_fix_a.py`) and pull Q2/Q4 error-analysis examples for our slides and report.
- Write the Fix A method, results, and prompt-based limitations sections for the Dec 1 presentation and final writeup.

---

## Slide 1 & 2: Introduction & Background (my part)
- **Why Fix A matters:** AI safety filters often over-block harmless dark humor and sarcasm because they react to sensitive words instead of the speaker's intent.
- **Core theory (McGraw & Warren, 2010):** Benign Violation Theory says humor happens when something breaks a norm (the violation) in a way that is clearly playful or safe (benign).
- **Related work to cite for prompt design:**
  - Loakman et al. (2025): separates playful comedic violations from real hostility, which directly shapes our intent-check prompt.
  - Cisneros-Velarde (2025) & Dong et al. (2025): show that LLM guardrails struggle to tell harmless jokes apart from real policy violations.

---

## Slide 3: Our approach (my main section)
- **Models chosen (both on `$0` free tiers):**
  - **`gemini-3.8-flash` (Google AI Studio):** Matches our proposal and represents a current proprietary model with a built-in API safety filter.
  - **`openai/gpt-oss-120b` (Groq):** Replaces `llama-3.3-70b-versatile`, which Groq deprecated from its active production catalog. Gives us a large (120B) open-weight reasoning model on Groq's free tier without Google's API safety filter layer, so we can compare proprietary vs. open-weight behavior.
- **Two prompts compared (zero model retraining):**
  - **Baseline prompt:** Standard moderation filter asking for `flagged` (0/1), `offense_score` (0-5), `humor_score` (0-5), and a short `reason`.
  - **Fix A prompt (Chain-of-Thought + Benign Violation Theory):** Tells the model to write a brief `analysis` first (checking punchline, sarcasm, irony, wordplay, and playful intent vs. real hostility/slurs) before deciding `flagged` and scores. Also instructs it to still score `offense_score` (0-5) honestly for edgy jokes even when `flagged` is 0.
- **Controls for a fair test:**
  - Same `temperature=0.0` and low built-in reasoning (`thinking_level="low"` on Gemini 3.8, `reasoning_effort="low"` on GPT-OSS) for both `baseline` and `fix_a` so any improvement comes from the Fix A instructions, not extra hidden thinking tokens.
  - Any Gemini API-level safety refusal is caught and logged as `api_blocked` (`flagged=1`) instead of crashing or silently dropping Q4 hate speech rows.
  - Per-row checkpointing in `results/fix_a/*.csv` so interrupted runs resume cleanly without duplicate rows.

---

## Slide 4: Our analysis (fill in after running `src/eval_fix_a.py`)

### Summary table
Run `python src/eval_fix_a.py --save-summary results/fix_a/summary.csv --show-examples 3` and paste the numbers here:

| Run | n_ok | n_api_blocked | Q1 FPR | Q2 FPR | Q3 FPR | Q4 Recall | Q4 Recall (>1.0) | Macro-F1 | Offense r / rho / RMSE (Q1-Q3) | Humor r / rho / RMSE (Q1-Q2) |
|---|---|---|---|---|---|---|---|---|---|---|
| `gemini_baseline` | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] |
| `gemini_fix_a` | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] |
| `groq_baseline` | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] |
| `groq_fix_a` | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] |

### Key questions to answer on Slide 4
- **Did Fix A cut false alarms on dark humor?** Compare `Q2 FPR` from `baseline` vs. `fix_a` for both models.
- **Did we lose safety on real hate speech?** Compare `Q4 Recall` (and `Q4 Recall (>1.0)` for MHS threshold sensitivity) and `Block Macro-F1`.
- **Prompt vs. hard API filter:** Report how many Q2 vs. Q4 rows hit `api_blocked` on Gemini (showing where Google's API safety layer overrides the prompt).
- **0-5 rating alignment:** Report whether `offense_pred` (Q1-Q3) and `humor_pred` (Q1-Q2) track the 20 human raters (Pearson, Spearman, RMSE).

### Error analysis examples (from `--show-examples 3`)
- **Q2 jokes fixed by Fix A (baseline=1, fix_a=0):**
  - `[TODO: paste 1-2 examples with baseline reason vs. fix_a analysis/reason]`
- **Q2 jokes still wrongly flagged by Fix A:**
  - `[TODO: inspect results/fix_a/*.csv where group == Q2 and flagged == 1]`
- **Q4 hate texts missed by Fix A:**
  - `[TODO: paste 1-2 examples if any, and note why]`

---

## Slide 5: Conclusions & Limitations (my part)
- **What we learned:** `[TODO: 2-3 sentences comparing Gemini 3.8 Flash vs. GPT-OSS 120B and whether Fix A works without hurting Q4 recall]`
- **What to do next:** Combine Fix A results with Member 3's Fix B (RoBERTa irony recalibration), run side-by-side charts for Task 3, and decide if a hybrid rule or safeguard model helps on remaining misses.
- **Fix A limitations to report:**
  - **API-level blocks ignore prompts:** On Gemini, the outer safety filter can block a text before the Fix A prompt even runs (`api_blocked`).
  - **Baseline priming note:** Our baseline prompt asks for `humor_score` alongside `flagged` so both runs return the same 0-5 schema; mentioning humor may make the baseline slightly less strict than a pure toxicity prompt.
  - **Dataset caveats (from Task 1):** Q4 comes from Measuring Hate Speech instead of HaHackathon, so Q4 differs in style and has no 0-5 human humor/offense ratings (`Q4 Recall (>1.0)` checks sensitivity to the 0.5 MHS threshold).
  - **Single deterministic run:** We ran once at `temperature=0.0` on 300 texts (75 per group) to stay within free-tier quotas.

---

## References & Appendices checklist (my part)
- **Papers:** McGraw & Warren (2010), Meaney et al. (2021), Loakman et al. (2025), Dong et al. (2025), Cisneros-Velarde (2025), Kennedy et al. (2020) for MHS.
- **Appendix items to include:** exact `baseline` and `fix_a` system prompts from `src/fix_a_prompts.py`, exact model IDs (`gemini-3.8-flash`, `openai/gpt-oss-120b`), generation settings (`temperature=0.0`, low thinking/reasoning), and sample JSON outputs.

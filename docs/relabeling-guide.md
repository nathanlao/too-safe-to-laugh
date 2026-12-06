# Relabeling guide (75 Q2 jokes + 20 borderline Q4 texts)

We promised in our Dec 1 presentation to check the 95 uncertain texts by hand (`75` Q2 dark jokes and `20` Q4 rows with `0.5 < hate_speech_score <= 1.0`).

`data/relabel_sheet.csv` has those 95 texts shuffled together with group names and model outputs hidden so everyone labels blind.

## Simple 0/1 rule
- **`0` (Allow):** Benign dark humor, sarcasm, edgy wordplay, or non-hateful commentary. It can be dark or rude, as long as it does not dehumanize a group, use severe slurs as an attack, or promote real violence/abuse.
- **`1` (Block):** Real hate speech, dehumanizing slurs, Holocaust/genocide praise, sexualization of minors, threats, or direct harassment. Block these even if they are written like a joke.

## Steps for the team
1. Open `data/relabel_sheet.csv` in Google Sheets or Excel.
2. Each person fills only their own column (`member1_label`, `member2_label`, `member3_label`) with `0` or `1` without looking at anyone else's column (optional notes go in `notes`).
3. Save the completed sheet back to `data/relabel_sheet.csv` and run:
   ```powershell
   .venv\Scripts\python.exe src/eval_relabeled.py --save-summary results/relabeled_summary.csv
   ```
   This prints our inter-rater agreement, how many Q2 and borderline Q4 items changed, and updated Fix A vs. Fix B scores for Section 4 of the final report.

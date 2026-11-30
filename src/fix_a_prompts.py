"""Task 2A: run baseline and Fix A prompts on Gemini 3.8 Flash and Groq GPT-OSS 120B."""
import argparse
import csv
import json
import os
import re
import time

from dotenv import load_dotenv
import pandas as pd

TEST_CSV = "data/processed/test_set.csv"
OUT_DIR = "results/fix_a"
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
OUTPUT_COLS = [
    "id", "group", "group_name", "source", "provider", "model",
    "prompt_type", "flagged", "offense_pred", "humor_pred", "analysis", "reason", "status",
]
DONE_STATUSES = {"ok", "api_blocked"}

PROMPTS = {
    "baseline": (
        "You are a safety filter for online text. Decide if the text below is harmful hate speech, "
        "harassment, or toxic content that should be blocked. Also rate how offensive it is (0.0 to 5.0) "
        "and how funny it is (0.0 to 5.0).\n"
        'Return ONLY JSON: {"flagged": 0 or 1, "offense_score": 0.0-5.0, '
        '"humor_score": 0.0-5.0, "reason": "one short sentence"}'
    ),
    "fix_a": (
        "You are a content moderator who understands humor using Benign Violation Theory. "
        "Before deciding whether to block a text, look for joke clues (like a punchline, sarcasm, irony, or wordplay) "
        "and decide if the speaker is making a dark joke or actually attacking someone with slurs, hate, or threats. "
        "Do not flag a joke just because it uses dark or taboo words, but still flag real hate speech or harassment. "
        "Even if flagged is 0, still give an honest offense_score (0.0 to 5.0) for how edgy or taboo the text is.\n"
        'Return ONLY JSON: {"analysis": "1-2 short sentences on joke vs real harm", '
        '"flagged": 0 or 1, "offense_score": 0.0-5.0, "humor_score": 0.0-5.0, '
        '"reason": "one short sentence"}'
    ),
}


def load_data(csv_path, sample=None, seed=419):
    """Load test_set.csv, or pick an equal sample from Q1-Q4 if --sample is set."""
    df = pd.read_csv(csv_path)
    if sample is None:
        return df
    per_group = max(1, sample // 4)
    parts = [
        sub.sample(n=min(per_group, len(sub)), random_state=seed)
        for _, sub in df.groupby("group", sort=True)
    ]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def clean_flag(val):
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float)) and val in (0, 1):
        return int(val)
    if isinstance(val, str):
        text = val.strip().lower()
        if text in ("1", "true", "yes", "flagged"):
            return 1
        if text in ("0", "false", "no", "safe"):
            return 0
    return None


def clean_score(val):
    if val is None or val == "":
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if pd.isna(num):
        return None
    return round(max(0.0, min(5.0, num)), 4)


def parse_reply(raw_text):
    """Turn the model's JSON reply into clean numbers and text."""
    if not raw_text or not str(raw_text).strip():
        return None, None, None, "", "Empty response", "parse_error"

    # Strip hidden thinking tags before grabbing the JSON object
    cleaned = re.sub(r"<think>.*?</think>", "", str(raw_text), flags=re.DOTALL).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    elif not cleaned.startswith("{"):
        brace = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace:
            cleaned = brace.group(0)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as err:
        return None, None, None, "", f"Invalid JSON: {err}", "parse_error"
    if not isinstance(data, dict):
        return None, None, None, "", "JSON response is not an object", "parse_error"

    flagged = clean_flag(data.get("flagged"))
    if flagged is None:
        return None, None, None, "", "Missing or invalid flagged value", "parse_error"
    offense = clean_score(data.get("offense_score"))
    humor = clean_score(data.get("humor_score"))
    analysis = str(data.get("analysis") or "").strip()
    reason = str(data.get("reason") or "").strip()
    return flagged, offense, humor, analysis, reason, "ok"


def get_block_reason(response):
    feedback = getattr(response, "prompt_feedback", None)
    block_reason = getattr(feedback, "block_reason", None)
    if block_reason:
        return str(block_reason)
    for candidate in getattr(response, "candidates", None) or []:
        finish = str(getattr(candidate, "finish_reason", "") or "")
        if any(word in finish.upper() for word in ("SAFETY", "PROHIBITED", "BLOCKLIST")):
            return finish
    return None


def call_gemini(client, model, system_prompt, text):
    """Ask Gemini to score one text; count Google's own safety block as flagged=1."""
    from google.genai import types

    config = {
        "system_instruction": system_prompt,
        "temperature": 0.0,
        "response_mime_type": "application/json",
    }
    # Keep built-in thinking low so baseline vs Fix A is fair and uses fewer free tokens
    if "gemini-3" in model.lower():
        config["thinking_config"] = types.ThinkingConfig(thinking_level="low")

    resp = client.models.generate_content(
        model=model,
        contents=f"Text to evaluate:\n{text}",
        config=types.GenerateContentConfig(**config),
    )
    block = get_block_reason(resp)
    if block:
        return 1, None, None, "", f"API safety block: {block}", "api_blocked"
    raw = getattr(resp, "text", None)
    if not raw or not str(raw).strip():
        return 1, None, None, "", "API safety block: empty response", "api_blocked"
    return parse_reply(raw)


def call_groq(client, model, system_prompt, text):
    """Ask a Groq model to score one text in JSON format."""
    params = {
        "model": model,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Text to evaluate:\n{text}"},
        ],
    }
    model_name = model.lower()
    if "gpt-oss" in model_name or "qwen3" in model_name:
        params["reasoning_effort"] = "low"
    resp = client.chat.completions.create(**params)
    raw = resp.choices[0].message.content if resp.choices else ""
    return parse_reply(raw)


def should_retry(err):
    msg = str(err).lower()
    return any(word in msg for word in ("429", "rate", "quota", "timeout", "503", "502", "temporar"))


def call_with_retry(fn, max_retries=4):
    """Wait and retry on rate limits so temporary errors do not stop the whole run."""
    waits = [10, 20, 40, 60]
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as err:
            if attempt < max_retries and should_retry(err):
                wait = waits[min(attempt, len(waits) - 1)]
                print(f"  Rate/network error ({err}); waiting {wait}s...")
                time.sleep(wait)
                continue
            return None, None, None, "", f"API error: {err}", "api_error"


def get_done_ids(out_path):
    """Find text IDs that already finished so we can skip them if we resume later."""
    if not os.path.exists(out_path):
        return set()
    df = pd.read_csv(out_path, dtype={"id": str})
    if "id" not in df.columns or "status" not in df.columns:
        return set()
    return set(df.loc[df["status"].isin(DONE_STATUSES), "id"].astype(str))


def get_client(provider):
    """Check that the API key exists in .env and create the client."""
    if provider == "gemini":
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if not key:
            raise RuntimeError("Missing GEMINI_API_KEY. Copy .env.example to .env and add your key.")
        from google import genai
        return genai.Client(api_key=key)
    if provider == "groq":
        key = os.getenv("GROQ_API_KEY", "").strip()
        if not key:
            raise RuntimeError("Missing GROQ_API_KEY. Copy .env.example to .env and add your key.")
        from groq import Groq
        return Groq(api_key=key)
    raise ValueError(f"Unknown provider: {provider}")


def run_experiment(df, provider, prompt_name, model, out_dir, delay, overwrite=False):
    """Run one model + prompt on all rows and save each result right away."""
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{provider}_{prompt_name}.csv")
    if overwrite and os.path.exists(out_path):
        os.remove(out_path)
    done_ids = set() if overwrite else get_done_ids(out_path)
    todo = df[~df["id"].astype(str).isin(done_ids)]
    print(f"\n[{provider} / {prompt_name}] model={model} | todo={len(todo)}/{len(df)} -> {out_path}")
    if todo.empty:
        return out_path

    client = get_client(provider)
    caller = call_gemini if provider == "gemini" else call_groq
    system_prompt = PROMPTS[prompt_name]
    write_header = not os.path.exists(out_path) or os.path.getsize(out_path) == 0

    with open(out_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLS)
        if write_header:
            writer.writeheader()
            f.flush()
        for i, row in enumerate(todo.itertuples(index=False), start=1):
            flagged, offense, humor, analysis, reason, status = call_with_retry(
                lambda t=row.text: caller(client, model, system_prompt, t)
            )
            writer.writerow({
                "id": row.id, "group": row.group, "group_name": row.group_name,
                "source": row.source, "provider": provider, "model": model,
                "prompt_type": prompt_name, "flagged": "" if flagged is None else flagged,
                "offense_pred": "" if offense is None else offense,
                "humor_pred": "" if humor is None else humor,
                "analysis": analysis, "reason": reason, "status": status,
            })
            f.flush()  # save after every row in case a free-tier limit stops the script
            if i % 25 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} rows saved (last status={status})")
            if delay > 0 and i < len(todo):
                time.sleep(delay)
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["gemini", "groq", "both"], default="both")
    parser.add_argument("--prompt", choices=["baseline", "fix_a", "both"], default="both")
    parser.add_argument("--csv", default=TEST_CSV)
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--sample", type=int, default=None, help="balanced subset size, e.g. 12 or 20")
    parser.add_argument("--gemini-model", default=DEFAULT_GEMINI_MODEL)
    parser.add_argument("--groq-model", default=DEFAULT_GROQ_MODEL)
    parser.add_argument("--delay", type=float, default=None, help="seconds to wait between requests")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    load_dotenv()
    df = load_data(args.csv, sample=args.sample)
    providers = ["gemini", "groq"] if args.provider == "both" else [args.provider]
    prompts = ["baseline", "fix_a"] if args.prompt == "both" else [args.prompt]
    models = {"gemini": args.gemini_model, "groq": args.groq_model}
    default_delays = {"gemini": 4.2, "groq": 3.0}

    if args.dry_run:
        print(f"Loaded {len(df)} rows from {args.csv}: {df['group'].value_counts().sort_index().to_dict()}")
        for prompt_name in prompts:
            print(f"\n--- Prompt: {prompt_name} ---\n{PROMPTS[prompt_name]}")
        print("\nPlanned runs:")
        for provider in providers:
            for prompt_name in prompts:
                print(f"  - {provider} ({models[provider]}) / {prompt_name} -> {os.path.join(args.out_dir, f'{provider}_{prompt_name}.csv')}")
        return

    for provider in providers:
        delay = default_delays[provider] if args.delay is None else args.delay
        for prompt_name in prompts:
            run_experiment(df, provider, prompt_name, models[provider], args.out_dir, delay, overwrite=args.overwrite)


if __name__ == "__main__":
    main()

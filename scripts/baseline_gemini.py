"""Stage 3 baseline: rate-limited Gemini zero-shot classifier on 200 samples."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types
from tqdm import tqdm

from fake_news.config import PATHS
from fake_news.data import processed_dir
from fake_news.metrics import compute_binary_metrics

SYSTEM_PROMPT = (
    "You are classifying whether a news article is REAL or FAKE based solely on "
    "its text. Respond with a single word: REAL or FAKE."
)


def parse_label(response_text: str | None) -> int | None:
    """Parse model output into 0 (Real) or 1 (Fake); return None if ambiguous."""
    if not response_text:
        return None
    upper = response_text.strip().upper()
    if upper.startswith("FAKE") or ("FAKE" in upper and "REAL" not in upper):
        return 1
    if upper.startswith("REAL") or ("REAL" in upper and "FAKE" not in upper):
        return 0
    return None


def classify_article(
    client: genai.Client,
    text: str,
    model_name: str,
    max_chars: int = 3000,
    max_retries: int = 3,
) -> tuple[int | None, str]:
    """Call Gemini with retry/backoff and return parsed binary prediction + raw text."""
    snippet = text[:max_chars]
    prompt = f"Classify this news article as REAL or FAKE:\n\n{snippet}"
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.0,
                    max_output_tokens=16,
                ),
            )
            raw = (response.text or "").strip()
            return parse_label(raw), raw
        except Exception as exc:  # noqa: BLE001 - rate limits and transient API errors
            wait_s = 5.0 * (2**attempt)
            print(f"\nAPI error ({exc}); retrying in {wait_s:.0f}s...")
            time.sleep(wait_s)
    return None, "ERROR"


def load_cached_preds(cache_path: Path) -> dict[int, dict]:
    """Load previously saved per-row predictions so interrupted runs resume cleanly."""
    cached: dict[int, dict] = {}
    if not cache_path.exists():
        return cached
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            cached[int(row["idx"])] = row
    return cached


def main() -> None:
    """Run Gemini zero-shot classification on the 200-sample WELFake slice."""
    parser = argparse.ArgumentParser(description="Gemini zero-shot fake news baseline")
    parser.add_argument("--model", default="gemini-2.5-flash", help="Gemini model ID")
    parser.add_argument("--rpm", type=float, default=12.0, help="Requests per minute cap")
    parser.add_argument("--limit", type=int, default=200, help="Number of samples to score")
    args = parser.parse_args()

    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise SystemExit(
            "GEMINI_API_KEY is not set. Add it to .env (see .env.example) and re-run."
        )

    sample_path = processed_dir() / "test_200.parquet"
    if not sample_path.exists():
        raise SystemExit(
            f"Missing {sample_path}. Run `python -m scripts.baselines` first."
        )

    df = pd.read_parquet(sample_path).head(args.limit).reset_index(drop=True)
    PATHS.reports.mkdir(parents=True, exist_ok=True)
    cache_path = PATHS.reports / "gemini_200_preds.jsonl"
    cached = load_cached_preds(cache_path)

    client = genai.Client(api_key=api_key)
    min_interval = 60.0 / max(args.rpm, 1.0)

    with cache_path.open("a", encoding="utf-8") as handle:
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Gemini zero-shot"):
            if idx in cached:
                continue
            started = time.monotonic()
            pred, raw_text = classify_article(client, row["full_text"], args.model)
            record = {
                "idx": idx,
                "y_true": int(row["label"]),
                "y_pred": pred,
                "raw": raw_text,
            }
            cached[idx] = record
            handle.write(json.dumps(record) + "\n")
            handle.flush()

            elapsed = time.monotonic() - started
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)

    records = [cached[i] for i in range(len(df))]
    valid = [r for r in records if r["y_pred"] in (0, 1)]
    unparsed = len(records) - len(valid)

    # Treat unparsed outputs honestly by reporting both parsed-only and strict counts.
    y_true = [r["y_true"] for r in valid]
    y_pred = [r["y_pred"] for r in valid]
    metrics = compute_binary_metrics(y_true, y_pred)
    summary = {
        "model": args.model,
        "samples_requested": len(df),
        "samples_parsed": len(valid),
        "unparsed_or_failed": unparsed,
        "metrics_on_parsed": metrics,
    }
    (PATHS.reports / "gemini_baseline_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(
        f"\n=== Gemini Zero-Shot ({args.model}) ===\n"
        f"  Parsed: {len(valid)}/{len(df)} (unparsed/failed: {unparsed})\n"
        f"  acc={metrics['accuracy']:.4f} | precision={metrics['precision']:.4f} "
        f"| recall={metrics['recall']:.4f} | f1={metrics['f1']:.4f}"
    )


if __name__ == "__main__":
    main()

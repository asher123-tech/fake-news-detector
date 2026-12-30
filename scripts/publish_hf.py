"""Stage 9: Generate Hugging Face Model Card and upload model to HF Hub."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi, get_token

from fake_news.config import PATHS


def render_model_card(repo_id: str) -> str:
    """Build a Hugging Face Model Card with an explicit non-fact-checker disclaimer."""
    eval_block = "_Pending GPU training run — populate by running `scripts/train_deberta.py` and `scripts/evaluate.py`._"
    eval_md_path = PATHS.reports / "evaluation_summary.md"
    deberta_json_path = PATHS.reports / "deberta_experiments.json"
    if deberta_json_path.exists():
        data = json.loads(deberta_json_path.read_text(encoding="utf-8"))
        best_name = data.get("best_experiment", "")
        best = next(
            (e for e in data.get("experiments", []) if e["experiment"] == best_name),
            None,
        )
        if best:
            eval_block = (
                f"- **Best run:** `{best_name}` (LR={best['learning_rate']:.0e}, "
                f"max_length={best['max_length']}, epochs={best['epochs']})\n"
                f"- **WELFake Test (In-Domain):** Accuracy `{best['test_accuracy']:.4f}`, "
                f"F1 `{best['test_f1']:.4f}`, ROC-AUC `{best['test_roc_auc']:.4f}`\n"
                f"- **LIAR Test (Cross-Dataset):** Accuracy `{best['liar_accuracy']:.4f}`, "
                f"F1 `{best['liar_f1']:.4f}`, ROC-AUC `{best['liar_roc_auc']:.4f}`"
            )
    elif eval_md_path.exists():
        eval_block = eval_md_path.read_text(encoding="utf-8").strip()

    return f"""---
language:
- en
license: mit
base_model: microsoft/deberta-v3-base
datasets:
- davanstrien/WELFake
- tasksource/liar
tags:
- text-classification
- fake-news-detection
- deberta-v3
pipeline_tag: text-classification
---

# {repo_id}

Fine-tuned `microsoft/deberta-v3-base` binary classifier (`0 = Real`, `1 = Fake`) trained on cleaned news articles from `davanstrien/WELFake`.

## Important Disclaimer: Not a Fact-Checker

> **This model is NOT a fact-checker.** It classifies linguistic, structural, and stylistic patterns learned from its training corpus (`davanstrien/WELFake`). It does not verify claims against external evidence or knowledge bases. A false claim written in neutral journalistic prose can be predicted as `Real`, and a true opinion piece or short political claim can be predicted as `Fake`.

## Training Data & Leakage Mitigation

- **Training corpus:** `davanstrien/WELFake` (72,134 raw rows -> 62,528 cleaned articles after removing 1,021 short texts, 8,585 duplicate bodies, wire datelines such as `(Reuters)`, publisher tags like `Breitbart`, `[VIDEO]` markers, photo credits, and URLs).
- **Splits:** Stratified 80/10/10 (`train=50,022`, `val=6,253`, `test=6,253`) with zero text overlap.
- **Cross-dataset test:** `tasksource/liar` test split (`1,283` short PolitiFact statements; `true`/`mostly-true`/`half-true` -> `Real`, `barely-true`/`false`/`pants-fire` -> `Fake`).

## Evaluation

{eval_block}

## Usage

```python
from transformers import pipeline

clf = pipeline("text-classification", model="{repo_id}")
print(clf("Senate lawmakers met Thursday to debate the transportation budget."))
```

## Limitations & Risks

- Strong domain shift when moving from multi-paragraph news articles (WELFake) to short spoken claims (LIAR).
- Sensitive to opinion/commentary writing styles and corpus-era entities (e.g., 2016 election vocabulary).
- Should never be used for automated content moderation or truth adjudication without human review.
"""


def main() -> None:
    """Write model card into model_dir and push artifacts to Hugging Face Hub."""
    parser = argparse.ArgumentParser(description="Publish model to Hugging Face Hub")
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Target HF repo ID, e.g. username/fake-news-deberta",
    )
    parser.add_argument(
        "--model-dir",
        default=str(PATHS.checkpoints / "deberta_best"),
        help="Local checkpoint directory to upload",
    )
    parser.add_argument("--private", action="store_true", help="Create private HF repo")
    parser.add_argument(
        "--card-only",
        action="store_true",
        help="Only write reports/MODEL_CARD.md without authenticating or uploading",
    )
    args = parser.parse_args()

    card_text = render_model_card(args.repo_id)
    PATHS.reports.mkdir(parents=True, exist_ok=True)
    preview_path = PATHS.reports / "MODEL_CARD.md"
    preview_path.write_text(card_text, encoding="utf-8")
    print(f"Wrote model card preview to {preview_path}")

    if args.card_only:
        return

    model_dir = Path(args.model_dir)
    if not model_dir.exists():
        raise SystemExit(
            f"Model directory not found: {model_dir}. "
            "Run Stage 4 training (scripts/train_deberta.py or Colab) first."
        )

    load_dotenv()
    env_token = os.getenv("HF_TOKEN", "").strip()
    token = env_token if env_token and env_token != "your_huggingface_token_here" else get_token()
    if not token:
        raise SystemExit(
            "Hugging Face authentication missing. Set HF_TOKEN in .env or run "
            "`hf auth login` / `huggingface-cli login`, then re-run this script."
        )

    (model_dir / "README.md").write_text(card_text, encoding="utf-8")

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    url = api.upload_folder(
        repo_id=args.repo_id,
        folder_path=str(model_dir),
        repo_type="model",
        commit_message="Upload fine-tuned fake-news-detector with model card",
    )
    print(f"Published model to: {url}")


if __name__ == "__main__":
    main()

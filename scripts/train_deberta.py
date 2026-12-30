"""Stage 4: Fine-tune DeBERTa-v3-base across 3 MLflow-tracked experiments."""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import mlflow
import pandas as pd
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    TrainingArguments,
    set_seed,
)

from fake_news.config import LABEL_NAMES, PATHS, RANDOM_SEED
from fake_news.data import processed_dir
from fake_news.metrics import compute_binary_metrics
from fake_news.modeling import (
    compute_hf_metrics,
    df_to_hf_dataset,
    make_trainer,
    predict_probabilities,
)

MODEL_ID = "microsoft/deberta-v3-base"


@dataclass(frozen=True)
class ExperimentConfig:
    """Hyperparameters for a single DeBERTa fine-tuning run."""

    name: str
    learning_rate: float
    max_length: int
    epochs: int
    batch_size: int
    grad_accum: int


EXPERIMENTS: tuple[ExperimentConfig, ...] = (
    ExperimentConfig(
        name="exp1_len256_lr2e5_ep2",
        learning_rate=2e-5,
        max_length=256,
        epochs=2,
        batch_size=16,
        grad_accum=1,
    ),
    ExperimentConfig(
        name="exp2_len512_lr2e5_ep2",
        learning_rate=2e-5,
        max_length=512,
        epochs=2,
        batch_size=8,
        grad_accum=2,
    ),
    ExperimentConfig(
        name="exp3_len512_lr3e5_ep3",
        learning_rate=3e-5,
        max_length=512,
        epochs=3,
        batch_size=8,
        grad_accum=2,
    ),
)


def build_training_args(
    cfg: ExperimentConfig,
    output_dir: Path,
) -> TrainingArguments:
    """Create TrainingArguments compatible with transformers 4.x/5.x and GPU precision."""
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16

    kwargs: dict = {
        "output_dir": str(output_dir),
        "learning_rate": cfg.learning_rate,
        "num_train_epochs": cfg.epochs,
        "per_device_train_batch_size": cfg.batch_size,
        "per_device_eval_batch_size": cfg.batch_size * 2,
        "gradient_accumulation_steps": cfg.grad_accum,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "max_grad_norm": 1.0,
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "f1",
        "greater_is_better": True,
        "save_total_limit": 1,
        "logging_steps": 100,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "seed": RANDOM_SEED,
        "report_to": "none",
    }
    params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in params:
        kwargs["eval_strategy"] = "epoch"
    else:
        kwargs["evaluation_strategy"] = "epoch"
    return TrainingArguments(**kwargs)


def dir_size_mb(path: Path) -> float:
    """Return total size of files under path in megabytes."""
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 2)


def run_experiment(
    cfg: ExperimentConfig,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    liar_df: pd.DataFrame,
    ckpt_root: Path,
) -> tuple[dict, pd.DataFrame, pd.DataFrame, Path]:
    """Train one DeBERTa configuration, log to MLflow, and return metrics & preds."""
    set_seed(RANDOM_SEED)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        num_labels=2,
        id2label=LABEL_NAMES,
        label2id={v: k for k, v in LABEL_NAMES.items()},
    )

    train_ds = df_to_hf_dataset(train_df, tokenizer, cfg.max_length)
    val_ds = df_to_hf_dataset(val_df, tokenizer, cfg.max_length)

    run_dir = ckpt_root / cfg.name
    training_args = build_training_args(cfg, run_dir)
    trainer = make_trainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_hf_metrics,
    )

    with mlflow.start_run(run_name=cfg.name):
        mlflow.log_params({"model_id": MODEL_ID, **asdict(cfg)})

        started = time.perf_counter()
        trainer.train()
        train_seconds = round(time.perf_counter() - started, 1)

        val_probs = predict_probabilities(
            trainer.model, tokenizer, val_df["full_text"].tolist(), cfg.max_length
        )
        infer_start = time.perf_counter()
        test_probs = predict_probabilities(
            trainer.model, tokenizer, test_df["full_text"].tolist(), cfg.max_length
        )
        infer_seconds = max(time.perf_counter() - infer_start, 1e-6)
        test_samples_per_sec = round(len(test_df) / infer_seconds, 2)
        liar_probs = predict_probabilities(
            trainer.model, tokenizer, liar_df["full_text"].tolist(), cfg.max_length
        )

        val_m = compute_binary_metrics(val_df["label"], (val_probs >= 0.5).astype(int), val_probs)
        test_m = compute_binary_metrics(test_df["label"], (test_probs >= 0.5).astype(int), test_probs)
        liar_m = compute_binary_metrics(liar_df["label"], (liar_probs >= 0.5).astype(int), liar_probs)

        total_params = sum(p.numel() for p in trainer.model.parameters())
        trainable_params = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)

        mlflow.log_metrics(
            {
                "train_seconds": train_seconds,
                "test_samples_per_sec": test_samples_per_sec,
                "val_accuracy": val_m["accuracy"] or 0.0,
                "val_f1": val_m["f1"] or 0.0,
                "val_roc_auc": val_m["roc_auc"] or 0.0,
                "test_accuracy": test_m["accuracy"] or 0.0,
                "test_f1": test_m["f1"] or 0.0,
                "test_roc_auc": test_m["roc_auc"] or 0.0,
                "liar_accuracy": liar_m["accuracy"] or 0.0,
                "liar_f1": liar_m["f1"] or 0.0,
                "liar_roc_auc": liar_m["roc_auc"] or 0.0,
            }
        )

    best_run_dir = run_dir / "best"
    trainer.save_model(str(best_run_dir))
    tokenizer.save_pretrained(str(best_run_dir))
    disk_mb = dir_size_mb(best_run_dir)

    # Free Colab disk & GPU memory before the next experiment.
    for ckpt in run_dir.glob("checkpoint-*"):
        shutil.rmtree(ckpt, ignore_errors=True)
    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    row = {
        "experiment": cfg.name,
        "learning_rate": cfg.learning_rate,
        "max_length": cfg.max_length,
        "epochs": cfg.epochs,
        "train_seconds": train_seconds,
        "test_samples_per_sec": test_samples_per_sec,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "disk_mb": disk_mb,
        "val_f1": val_m["f1"],
        "test_accuracy": test_m["accuracy"],
        "test_f1": test_m["f1"],
        "test_roc_auc": test_m["roc_auc"],
        "liar_accuracy": liar_m["accuracy"],
        "liar_f1": liar_m["f1"],
        "liar_roc_auc": liar_m["roc_auc"],
    }
    test_pred_df = pd.DataFrame(
        {"y_true": test_df["label"].values, "y_prob": test_probs}
    )
    liar_pred_df = pd.DataFrame(
        {"y_true": liar_df["label"].values, "y_prob": liar_probs}
    )
    return row, test_pred_df, liar_pred_df, best_run_dir


def format_markdown_table(rows: list[dict]) -> str:
    """Render experiment results as a Markdown comparison table."""
    header = (
        "| Experiment | LR | Max Len | Epochs | Train (s) | Val F1 | "
        "Test Acc | Test F1 | Test AUC | LIAR Acc | LIAR F1 |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    lines = [header]
    for r in rows:
        lines.append(
            f"| {r['experiment']} | {r['learning_rate']:.0e} | {r['max_length']} | "
            f"{r['epochs']} | {r['train_seconds']} | {r['val_f1']:.4f} | "
            f"{r['test_accuracy']:.4f} | {r['test_f1']:.4f} | {r['test_roc_auc']:.4f} | "
            f"{r['liar_accuracy']:.4f} | {r['liar_f1']:.4f} |"
        )
    return "\n".join(lines)


def main() -> None:
    """Run all DeBERTa-v3-base experiments, log to MLflow, and save the best model."""
    parser = argparse.ArgumentParser(description="Fine-tune DeBERTa-v3-base")
    parser.add_argument("--train-limit", type=int, default=0, help="Optional row cap for quick smoke tests")
    parser.add_argument("--eval-limit", type=int, default=0, help="Optional eval row cap for smoke tests")
    parser.add_argument("--mlflow-uri", default=str(PATHS.mlruns), help="MLflow tracking URI")
    args = parser.parse_args()

    data_dir = processed_dir()
    train_df = pd.read_parquet(data_dir / "train.parquet")
    val_df = pd.read_parquet(data_dir / "val.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")
    liar_df = pd.read_parquet(data_dir / "liar_test.parquet")

    if args.train_limit > 0:
        train_df = train_df.head(args.train_limit)
    if args.eval_limit > 0:
        val_df = val_df.head(args.eval_limit)
        test_df = test_df.head(args.eval_limit)
        liar_df = liar_df.head(args.eval_limit)

    tracking_uri = args.mlflow_uri
    if "://" not in tracking_uri:
        tracking_uri = Path(tracking_uri).resolve().as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("fake-news-deberta")

    ckpt_root = PATHS.checkpoints / "deberta_runs"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    PATHS.reports.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    best_val_f1 = -1.0
    best_dir: Path | None = None
    best_test_preds: pd.DataFrame | None = None
    best_liar_preds: pd.DataFrame | None = None
    best_name = ""

    for cfg in EXPERIMENTS:
        print(f"\n=== Running {cfg.name} ===")
        row, test_preds, liar_preds, model_dir = run_experiment(
            cfg, train_df, val_df, test_df, liar_df, ckpt_root
        )
        results.append(row)
        if (row["val_f1"] or 0.0) > best_val_f1:
            best_val_f1 = row["val_f1"] or 0.0
            best_dir = model_dir
            best_test_preds = test_preds
            best_liar_preds = liar_preds
            best_name = cfg.name

    best_target = PATHS.checkpoints / "deberta_best"
    if best_dir is not None:
        if best_target.exists():
            shutil.rmtree(best_target)
        shutil.copytree(best_dir, best_target)

    if best_test_preds is not None and best_liar_preds is not None:
        best_test_preds.to_parquet(PATHS.reports / "deberta_test_preds.parquet", index=False)
        best_liar_preds.to_parquet(PATHS.reports / "deberta_liar_preds.parquet", index=False)

    table_md = format_markdown_table(results)
    payload = {"best_experiment": best_name, "experiments": results}
    (PATHS.reports / "deberta_experiments.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    (PATHS.reports / "deberta_experiments.md").write_text(
        table_md + "\n", encoding="utf-8"
    )

    print(f"\nBest experiment by Val F1: {best_name} (saved to {best_target})\n")
    print(table_md)


if __name__ == "__main__":
    main()

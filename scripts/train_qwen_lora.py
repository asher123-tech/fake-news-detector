"""Stage 5: LoRA fine-tune Qwen2.5-1.5B for fake news classification."""

from __future__ import annotations

import argparse
import inspect
import json
import shutil
import time
from pathlib import Path

import mlflow
import pandas as pd
import torch
from peft import LoraConfig, TaskType, get_peft_model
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

QWEN_MODEL_ID = "Qwen/Qwen2.5-1.5B"


def dir_size_mb(path: Path) -> float:
    """Return total size of files under path in megabytes."""
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 2)


def build_qwen_training_args(
    output_dir: Path,
    learning_rate: float,
    epochs: int,
    batch_size: int,
    grad_accum: int,
) -> TrainingArguments:
    """Create GPU-friendly TrainingArguments for Qwen2.5-1.5B LoRA."""
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16

    kwargs: dict = {
        "output_dir": str(output_dir),
        "learning_rate": learning_rate,
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size * 2,
        "gradient_accumulation_steps": grad_accum,
        "gradient_checkpointing": torch.cuda.is_available(),
        "weight_decay": 0.01,
        "warmup_ratio": 0.05,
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


def main() -> None:
    """Fine-tune Qwen2.5-1.5B with LoRA, log to MLflow, and save metrics & preds."""
    parser = argparse.ArgumentParser(description="LoRA fine-tune Qwen2.5-1.5B")
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--eval-limit", type=int, default=0)
    parser.add_argument("--mlflow-uri", default=str(PATHS.mlruns))
    args = parser.parse_args()

    set_seed(RANDOM_SEED)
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

    tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else (torch.float16 if torch.cuda.is_available() else torch.float32)
    )
    base_model = AutoModelForSequenceClassification.from_pretrained(
        QWEN_MODEL_ID,
        num_labels=2,
        id2label=LABEL_NAMES,
        label2id={v: k for k, v in LABEL_NAMES.items()},
        torch_dtype=dtype,
    )
    base_model.config.pad_token_id = tokenizer.pad_token_id
    if torch.cuda.is_available():
        base_model.enable_input_require_grads()

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    train_ds = df_to_hf_dataset(train_df, tokenizer, args.max_length)
    val_ds = df_to_hf_dataset(val_df, tokenizer, args.max_length)

    run_dir = PATHS.checkpoints / "qwen_lora_run"
    best_dir = PATHS.checkpoints / "qwen_lora_best"
    PATHS.reports.mkdir(parents=True, exist_ok=True)

    tracking_uri = args.mlflow_uri
    if "://" not in tracking_uri:
        tracking_uri = Path(tracking_uri).resolve().as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("fake-news-qwen-lora")

    training_args = build_qwen_training_args(
        run_dir, args.learning_rate, args.epochs, args.batch_size, args.grad_accum
    )
    trainer = make_trainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_hf_metrics,
    )

    with mlflow.start_run(run_name=f"qwen2.5-1.5b-lora-r{args.lora_r}"):
        mlflow.log_params(
            {
                "model_id": QWEN_MODEL_ID,
                "learning_rate": args.learning_rate,
                "max_length": args.max_length,
                "epochs": args.epochs,
                "lora_r": args.lora_r,
                "total_params": total_params,
                "trainable_params": trainable_params,
            }
        )

        started = time.perf_counter()
        trainer.train()
        train_seconds = round(time.perf_counter() - started, 1)

        val_probs = predict_probabilities(
            trainer.model, tokenizer, val_df["full_text"].tolist(), args.max_length
        )
        infer_start = time.perf_counter()
        test_probs = predict_probabilities(
            trainer.model, tokenizer, test_df["full_text"].tolist(), args.max_length
        )
        infer_seconds = max(time.perf_counter() - infer_start, 1e-6)
        test_samples_per_sec = round(len(test_df) / infer_seconds, 2)

        liar_probs = predict_probabilities(
            trainer.model, tokenizer, liar_df["full_text"].tolist(), args.max_length
        )

        val_m = compute_binary_metrics(val_df["label"], (val_probs >= 0.5).astype(int), val_probs)
        test_m = compute_binary_metrics(test_df["label"], (test_probs >= 0.5).astype(int), test_probs)
        liar_m = compute_binary_metrics(liar_df["label"], (liar_probs >= 0.5).astype(int), liar_probs)

        mlflow.log_metrics(
            {
                "train_seconds": train_seconds,
                "test_samples_per_sec": test_samples_per_sec,
                "val_f1": val_m["f1"] or 0.0,
                "test_accuracy": test_m["accuracy"] or 0.0,
                "test_f1": test_m["f1"] or 0.0,
                "test_roc_auc": test_m["roc_auc"] or 0.0,
                "liar_accuracy": liar_m["accuracy"] or 0.0,
                "liar_f1": liar_m["f1"] or 0.0,
                "liar_roc_auc": liar_m["roc_auc"] or 0.0,
            }
        )

    if best_dir.exists():
        shutil.rmtree(best_dir)
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))
    shutil.rmtree(run_dir, ignore_errors=True)
    disk_mb = dir_size_mb(best_dir)

    pd.DataFrame({"y_true": test_df["label"].values, "y_prob": test_probs}).to_parquet(
        PATHS.reports / "qwen_test_preds.parquet", index=False
    )
    pd.DataFrame({"y_true": liar_df["label"].values, "y_prob": liar_probs}).to_parquet(
        PATHS.reports / "qwen_liar_preds.parquet", index=False
    )

    summary = {
        "model": QWEN_MODEL_ID,
        "method": f"LoRA (r={args.lora_r})",
        "max_length": args.max_length,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "adapter_disk_mb": disk_mb,
        "train_seconds": train_seconds,
        "test_samples_per_sec": test_samples_per_sec,
        "val_metrics": val_m,
        "test_metrics": test_m,
        "liar_metrics": liar_m,
    }
    (PATHS.reports / "qwen_lora_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

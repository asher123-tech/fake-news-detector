"""Shared Transformer dataset, trainer, and inference helpers."""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import PreTrainedModel, PreTrainedTokenizerBase, Trainer

from fake_news.metrics import compute_binary_metrics


def df_to_hf_dataset(
    df: pd.DataFrame,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
) -> Dataset:
    """Convert a DataFrame with full_text & label into a tokenized HF Dataset."""
    ds = Dataset.from_pandas(
        df[["full_text", "label"]].rename(columns={"label": "labels"}),
        preserve_index=False,
    )

    def _tokenize(batch: dict[str, list[Any]]) -> dict[str, Any]:
        return tokenizer(
            batch["full_text"],
            truncation=True,
            max_length=max_length,
        )

    tokenized = ds.map(_tokenize, batched=True, remove_columns=["full_text"])
    return tokenized


def compute_hf_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
    """Trainer compute_metrics callback returning accuracy, f1, and roc_auc."""
    logits, labels = eval_pred
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
    fake_probs = probs[:, 1]
    preds = np.argmax(logits, axis=1)
    metrics = compute_binary_metrics(labels, preds, fake_probs)
    return {
        "accuracy": float(metrics["accuracy"] or 0.0),
        "f1": float(metrics["f1"] or 0.0),
        "roc_auc": float(metrics["roc_auc"] or 0.0),
    }


def make_trainer(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    **kwargs: Any,
) -> Trainer:
    """Instantiate Trainer compatibly across transformers 4.x and 5.x."""
    params = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in params:
        kwargs["processing_class"] = tokenizer
    else:
        kwargs["tokenizer"] = tokenizer
    return Trainer(model=model, **kwargs)


@torch.inference_mode()
def predict_probabilities(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    max_length: int = 512,
    batch_size: int = 32,
) -> np.ndarray:
    """Run batched inference and return P(Fake) probabilities in [0, 1]."""
    device = next(model.parameters()).device
    model.eval()
    probs_list: list[np.ndarray] = []

    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        enc = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        logits = model(**enc).logits
        probs = torch.softmax(logits.float(), dim=-1)[:, 1]
        probs_list.append(probs.cpu().numpy())

    return np.concatenate(probs_list, axis=0) if probs_list else np.array([])

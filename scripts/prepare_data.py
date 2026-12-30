"""Stage 2 script: prepare WELFake & LIAR datasets and measure cleaning impact."""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from fake_news.config import PATHS, RANDOM_SEED
from fake_news.data import (
    LIAR_DATASET_ID,
    WELFAKE_DATASET_ID,
    clean_welfake,
    load_liar_test,
    load_raw_welfake,
    processed_dir,
    split_welfake,
)


def evaluate_tfidf_probe(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    max_features: int = 20000,
) -> tuple[float, float, list[str], list[str]]:
    """Train a fast TF-IDF + Logistic Regression probe to expose giveaway leakage."""
    vectorizer = TfidfVectorizer(max_features=max_features, stop_words="english")
    x_train = vectorizer.fit_transform(train_df["full_text"])
    x_test = vectorizer.transform(test_df["full_text"])

    clf = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)
    clf.fit(x_train, train_df["label"])
    preds = clf.predict(x_test)

    acc = float(accuracy_score(test_df["label"], preds))
    f1 = float(f1_score(test_df["label"], preds))

    vocab = np.array(vectorizer.get_feature_names_out())
    coefs = clf.coef_[0]
    top_real = vocab[np.argsort(coefs)[:10]].tolist()
    top_fake = vocab[np.argsort(coefs)[-10:][::-1]].tolist()
    return acc, f1, top_real, top_fake


def main() -> None:
    """Download, clean, split, and save datasets; print before/after metrics."""
    print(f"Training dataset : {WELFAKE_DATASET_ID} (0=Real, 1=Fake)")
    print(f"Cross-test dataset: {LIAR_DATASET_ID} (0=Real, 1=Fake)")

    raw_df = load_raw_welfake()
    raw_train, raw_test = train_test_split(
        raw_df, test_size=0.1, random_state=RANDOM_SEED, stratify=raw_df["label"]
    )
    raw_acc, raw_f1, raw_real_feats, raw_fake_feats = evaluate_tfidf_probe(
        raw_train, raw_test
    )

    clean_df, stats = clean_welfake(raw_df)
    train_df, val_df, test_df = split_welfake(clean_df)
    clean_acc, clean_f1, clean_real_feats, clean_fake_feats = evaluate_tfidf_probe(
        train_df, test_df
    )

    liar_test_df = load_liar_test(apply_cleaning=True)

    out_dir = processed_dir()
    train_df.to_parquet(out_dir / "train.parquet", index=False)
    val_df.to_parquet(out_dir / "val.parquet", index=False)
    test_df.to_parquet(out_dir / "test.parquet", index=False)
    liar_test_df.to_parquet(out_dir / "liar_test.parquet", index=False)

    summary = {
        "welfake_dataset": WELFAKE_DATASET_ID,
        "liar_dataset": LIAR_DATASET_ID,
        "cleaning_stats": stats,
        "splits": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
            "liar_test": len(liar_test_df),
        },
        "tfidf_probe_before_cleaning": {
            "accuracy": round(raw_acc, 4),
            "f1": round(raw_f1, 4),
            "top_real_tokens": raw_real_feats,
            "top_fake_tokens": raw_fake_feats,
        },
        "tfidf_probe_after_cleaning": {
            "accuracy": round(clean_acc, 4),
            "f1": round(clean_f1, 4),
            "top_real_tokens": clean_real_feats,
            "top_fake_tokens": clean_fake_feats,
        },
    }
    PATHS.reports.mkdir(parents=True, exist_ok=True)
    (PATHS.reports / "data_cleaning_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n--- Cleaning Summary ---")
    for k, v in stats.items():
        print(f"  {k}: {v:,}")
    print(
        f"\nSplits saved to {out_dir}: "
        f"train={len(train_df):,}, val={len(val_df):,}, "
        f"test={len(test_df):,}, liar_test={len(liar_test_df):,}"
    )
    print("\n--- TF-IDF + LogReg Probe (Before vs After Cleaning) ---")
    print(f"  Before cleaning: accuracy={raw_acc:.4f}, F1={raw_f1:.4f}")
    print(f"    Top Real tokens: {raw_real_feats}")
    print(f"    Top Fake tokens: {raw_fake_feats}")
    print(f"  After cleaning : accuracy={clean_acc:.4f}, F1={clean_f1:.4f}")
    print(f"    Top Real tokens: {clean_real_feats}")
    print(f"    Top Fake tokens: {clean_fake_feats}")


if __name__ == "__main__":
    main()

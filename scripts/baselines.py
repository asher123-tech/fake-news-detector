"""Stage 3 baselines: Majority class and TF-IDF + Logistic Regression."""

from __future__ import annotations

import json

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from fake_news.config import PATHS, RANDOM_SEED
from fake_news.data import processed_dir
from fake_news.metrics import compute_binary_metrics


def create_200_sample_slice(test_df: pd.DataFrame) -> pd.DataFrame:
    """Create a deterministic stratified 200-sample slice for Gemini comparison."""
    _, sample_df = train_test_split(
        test_df,
        test_size=200,
        random_state=RANDOM_SEED,
        stratify=test_df["label"],
    )
    return sample_df.reset_index(drop=True)


def evaluate_model(
    model: Pipeline | DummyClassifier,
    df: pd.DataFrame,
) -> dict[str, float | None]:
    """Run predictions and compute metrics on a dataframe with full_text & label."""
    preds = model.predict(df["full_text"])
    probs = model.predict_proba(df["full_text"])[:, 1]
    return compute_binary_metrics(df["label"], preds, probs)


def main() -> None:
    """Train and evaluate Majority and TF-IDF + LogReg baselines."""
    data_dir = processed_dir()
    train_df = pd.read_parquet(data_dir / "train.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")
    liar_df = pd.read_parquet(data_dir / "liar_test.parquet")

    sample_200_path = data_dir / "test_200.parquet"
    sample_200_df = create_200_sample_slice(test_df)
    sample_200_df.to_parquet(sample_200_path, index=False)

    # 1. Majority-class baseline
    majority = DummyClassifier(strategy="most_frequent")
    majority.fit(train_df["full_text"], train_df["label"])

    # 2. TF-IDF + Logistic Regression baseline
    tfidf_clf = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=30000,
                    ngram_range=(1, 2),
                    stop_words="english",
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(max_iter=1000, C=2.0, random_state=RANDOM_SEED),
            ),
        ]
    )
    tfidf_clf.fit(train_df["full_text"], train_df["label"])

    PATHS.checkpoints.mkdir(parents=True, exist_ok=True)
    joblib.dump(tfidf_clf, PATHS.checkpoints / "tfidf_logreg.joblib")

    results = {
        "majority_class": {
            "welfake_test": evaluate_model(majority, test_df),
            "welfake_200": evaluate_model(majority, sample_200_df),
            "liar_test": evaluate_model(majority, liar_df),
        },
        "tfidf_logreg": {
            "welfake_test": evaluate_model(tfidf_clf, test_df),
            "welfake_200": evaluate_model(tfidf_clf, sample_200_df),
            "liar_test": evaluate_model(tfidf_clf, liar_df),
        },
    }

    PATHS.reports.mkdir(parents=True, exist_ok=True)
    (PATHS.reports / "baselines_summary.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    print("Saved 200-sample evaluation slice to:", sample_200_path)
    for model_name, splits in results.items():
        print(f"\n=== {model_name} ===")
        for split_name, metrics in splits.items():
            print(
                f"  {split_name:14s} | acc={metrics['accuracy']:.4f} "
                f"| f1={metrics['f1']:.4f} | roc_auc={metrics['roc_auc']}"
            )


if __name__ == "__main__":
    main()

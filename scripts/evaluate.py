"""Stage 6: In-domain and cross-dataset evaluation, calibration, and plots."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    brier_score_loss,
    confusion_matrix,
    roc_curve,
)

from fake_news.config import PATHS
from fake_news.data import processed_dir
from fake_news.metrics import compute_binary_metrics


def load_model_predictions(
    welfake_df: pd.DataFrame,
    liar_df: pd.DataFrame,
) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Collect (y_true, y_prob) predictions for every trained model on disk."""
    preds: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}

    tfidf_path = PATHS.checkpoints / "tfidf_logreg.joblib"
    if tfidf_path.exists():
        clf = joblib.load(tfidf_path)
        preds["TF-IDF + LogReg"] = {
            "WELFake (In-Domain)": (
                welfake_df["label"].to_numpy(),
                clf.predict_proba(welfake_df["full_text"])[:, 1],
            ),
            "LIAR (Cross-Dataset)": (
                liar_df["label"].to_numpy(),
                clf.predict_proba(liar_df["full_text"])[:, 1],
            ),
        }

    for label, prefix in (
        ("DeBERTa-v3-base", "deberta"),
        ("Qwen2.5-1.5B (LoRA)", "qwen"),
    ):
        wf_path = PATHS.reports / f"{prefix}_test_preds.parquet"
        li_path = PATHS.reports / f"{prefix}_liar_preds.parquet"
        if wf_path.exists() and li_path.exists():
            wf_p = pd.read_parquet(wf_path)
            li_p = pd.read_parquet(li_path)
            preds[label] = {
                "WELFake (In-Domain)": (
                    wf_p["y_true"].to_numpy(),
                    wf_p["y_prob"].to_numpy(),
                ),
                "LIAR (Cross-Dataset)": (
                    li_p["y_true"].to_numpy(),
                    li_p["y_prob"].to_numpy(),
                ),
            }
    return preds


def plot_confusion_matrices(
    preds: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    out_path: Path,
) -> None:
    """Save a grid of confusion matrices for each model across both datasets."""
    models = list(preds.keys())
    splits = ["WELFake (In-Domain)", "LIAR (Cross-Dataset)"]
    fig, axes = plt.subplots(
        len(models),
        len(splits),
        figsize=(9, 4 * len(models)),
        squeeze=False,
    )
    for r, model_name in enumerate(models):
        for c, split_name in enumerate(splits):
            y_true, y_prob = preds[model_name][split_name]
            y_pred = (y_prob >= 0.5).astype(int)
            cm = confusion_matrix(y_true, y_pred)
            disp = ConfusionMatrixDisplay(cm, display_labels=["Real (0)", "Fake (1)"])
            disp.plot(ax=axes[r, c], colorbar=False, cmap="Blues", values_format="d")
            axes[r, c].set_title(f"{model_name}\n{split_name}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_roc_and_calibration(
    preds: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    roc_path: Path,
    cal_path: Path,
) -> None:
    """Save side-by-side ROC curves and calibration reliability curves."""
    splits = ["WELFake (In-Domain)", "LIAR (Cross-Dataset)"]

    # ROC curves
    fig_roc, axes_roc = plt.subplots(1, 2, figsize=(11, 4.5))
    for c, split_name in enumerate(splits):
        ax = axes_roc[c]
        for model_name, split_map in preds.items():
            y_true, y_prob = split_map[split_name]
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            m = compute_binary_metrics(y_true, (y_prob >= 0.5).astype(int), y_prob)
            ax.plot(fpr, tpr, label=f"{model_name} (AUC={m['roc_auc']:.3f})")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random (0.500)")
        ax.set_title(f"ROC Curve — {split_name}")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(alpha=0.25)
    fig_roc.tight_layout()
    fig_roc.savefig(roc_path, dpi=150)
    plt.close(fig_roc)

    # Calibration curves
    fig_cal, axes_cal = plt.subplots(1, 2, figsize=(11, 4.5))
    for c, split_name in enumerate(splits):
        ax = axes_cal[c]
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfectly calibrated")
        for model_name, split_map in preds.items():
            y_true, y_prob = split_map[split_name]
            prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10)
            brier = brier_score_loss(y_true, y_prob)
            ax.plot(
                prob_pred,
                prob_true,
                marker="o",
                label=f"{model_name} (Brier={brier:.3f})",
            )
        ax.set_title(f"Calibration Curve — {split_name}")
        ax.set_xlabel("Mean Predicted P(Fake)")
        ax.set_ylabel("Observed Fraction Fake")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.25)
    fig_cal.tight_layout()
    fig_cal.savefig(cal_path, dpi=150)
    plt.close(fig_cal)


def main() -> None:
    """Evaluate all available models on WELFake test and LIAR test and save plots."""
    data_dir = processed_dir()
    welfake_df = pd.read_parquet(data_dir / "test.parquet")
    liar_df = pd.read_parquet(data_dir / "liar_test.parquet")

    preds = load_model_predictions(welfake_df, liar_df)
    if not preds:
        raise SystemExit("No trained model predictions or checkpoints found.")

    fig_dir = PATHS.reports / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_confusion_matrices(preds, fig_dir / "confusion_matrices.png")
    plot_roc_and_calibration(
        preds,
        fig_dir / "roc_curves.png",
        fig_dir / "calibration_curves.png",
    )

    summary: dict[str, dict[str, dict]] = {}
    md_rows = [
        "| Model | Split | Accuracy | F1 | ROC-AUC | Brier | Confusion Matrix [[TN, FP], [FN, TP]] |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for model_name, split_map in preds.items():
        summary[model_name] = {}
        for split_name, (y_true, y_prob) in split_map.items():
            y_pred = (y_prob >= 0.5).astype(int)
            m = compute_binary_metrics(y_true, y_pred, y_prob)
            brier = round(float(brier_score_loss(y_true, y_prob)), 4)
            cm = confusion_matrix(y_true, y_pred).tolist()
            summary[model_name][split_name] = {
                **m,
                "brier_score": brier,
                "confusion_matrix": cm,
            }
            md_rows.append(
                f"| {model_name} | {split_name} | {m['accuracy']:.4f} | "
                f"{m['f1']:.4f} | {m['roc_auc']:.4f} | {brier:.4f} | {cm} |"
            )

    (PATHS.reports / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    table_md = "\n".join(md_rows)
    (PATHS.reports / "evaluation_summary.md").write_text(
        table_md + "\n", encoding="utf-8"
    )
    print(table_md)
    print(f"\nSaved plots to {fig_dir}")


if __name__ == "__main__":
    main()

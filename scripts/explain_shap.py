"""Stage 7: SHAP token highlights for 10 correct & 10 wrong predictions + error report."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from fake_news.config import LABEL_NAMES, PATHS
from fake_news.data import processed_dir

# Optional torch/transformers imports only needed when explaining DeBERTa.
try:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
except ImportError:  # pragma: no cover - optional when explaining TF-IDF locally
    torch = None
    AutoModelForSequenceClassification = None
    AutoTokenizer = None


def select_examples(
    df: pd.DataFrame,
    probs: np.ndarray,
    n_correct: int = 10,
    n_wrong: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select balanced correct and wrong predictions with probabilities attached."""
    work = df.copy().reset_index(drop=True)
    work["y_prob"] = probs
    work["y_pred"] = (probs >= 0.5).astype(int)
    work["correct"] = work["y_pred"] == work["label"]

    correct_df = work[work["correct"]]
    half_c = n_correct // 2
    corr_real = correct_df[correct_df["label"] == 0].sort_values("y_prob").head(half_c)
    corr_fake = correct_df[correct_df["label"] == 1].sort_values("y_prob", ascending=False).head(n_correct - half_c)
    picked_correct = pd.concat([corr_real, corr_fake], ignore_index=True)

    wrong_df = work[~work["correct"]]
    half_w = n_wrong // 2
    false_pos = wrong_df[wrong_df["label"] == 0].sort_values("y_prob", ascending=False).head(half_w)
    false_neg = wrong_df[wrong_df["label"] == 1].sort_values("y_prob").head(n_wrong - half_w)
    picked_wrong = pd.concat([false_pos, false_neg], ignore_index=True)
    return picked_correct, picked_wrong


def explain_with_tfidf(
    model_path: Path,
    train_df: pd.DataFrame,
    samples_df: pd.DataFrame,
) -> list[dict]:
    """Compute exact LinearExplainer SHAP token values for TF-IDF + LogReg."""
    pipeline = joblib.load(model_path)
    vec = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]

    x_bg = vec.transform(train_df["full_text"].head(1000))
    explainer = shap.LinearExplainer(clf, x_bg)

    x_samples = vec.transform(samples_df["full_text"])
    shap_vals = explainer.shap_values(x_samples)
    feature_names = np.array(vec.get_feature_names_out())

    explanations: list[dict] = []
    for idx, row in samples_df.iterrows():
        row_vec = x_samples[idx].toarray().ravel()
        row_shap = shap_vals[idx]
        present = np.where(row_vec > 0)[0]
        token_scores = [
            (str(feature_names[j]), float(row_shap[j])) for j in present
        ]
        token_scores.sort(key=lambda pair: pair[1], reverse=True)
        explanations.append(
            {
                "y_true": LABEL_NAMES[int(row["label"])],
                "y_pred": LABEL_NAMES[int(row["y_pred"])],
                "p_fake": round(float(row["y_prob"]), 4),
                "correct": bool(row["correct"]),
                "snippet": row["full_text"][:280],
                "top_fake_tokens": [
                    {"token": t, "shap": round(s, 4)} for t, s in token_scores[:8] if s > 0
                ],
                "top_real_tokens": [
                    {"token": t, "shap": round(s, 4)}
                    for t, s in sorted(token_scores, key=lambda pair: pair[1])[:8]
                    if s < 0
                ],
            }
        )
    return explanations


def explain_with_deberta(
    model_dir: Path,
    samples_df: pd.DataFrame,
    max_length: int = 256,
) -> list[dict]:
    """Compute token-level Partition SHAP values for DeBERTa-v3-base."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to(device)
    model.eval()

    def _predict(texts: list[str]) -> np.ndarray:
        enc = tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            logits = model(**enc).logits
            return torch.softmax(logits.float(), dim=-1).cpu().numpy()

    explainer = shap.Explainer(_predict, shap.maskers.Text(tokenizer))
    texts = [t[:1500] for t in samples_df["full_text"].tolist()]
    shap_values = explainer(texts, max_evals=250)

    explanations: list[dict] = []
    for idx, row in samples_df.iterrows():
        tokens = shap_values.data[idx]
        vals = shap_values.values[idx][:, 1]
        pairs = [
            (str(tok).strip(), float(val))
            for tok, val in zip(tokens, vals)
            if str(tok).strip()
        ]
        pairs.sort(key=lambda pair: pair[1], reverse=True)
        explanations.append(
            {
                "y_true": LABEL_NAMES[int(row["label"])],
                "y_pred": LABEL_NAMES[int(row["y_pred"])],
                "p_fake": round(float(row["y_prob"]), 4),
                "correct": bool(row["correct"]),
                "snippet": row["full_text"][:280],
                "top_fake_tokens": [
                    {"token": t, "shap": round(s, 4)} for t, s in pairs[:8] if s > 0
                ],
                "top_real_tokens": [
                    {"token": t, "shap": round(s, 4)}
                    for t, s in sorted(pairs, key=lambda pair: pair[1])[:8]
                    if s < 0
                ],
            }
        )
    return explanations


def render_html_report(explanations: list[dict], model_name: str, out_path: Path) -> None:
    """Write a readable HTML summary of token highlights for correct & wrong examples."""
    blocks = [
        "<html><head><meta charset='utf-8'><title>SHAP Explanations</title>",
        "<style>body{font-family:sans-serif;max-width:960px;margin:24px auto;line-height:1.5}"
        ".card{border:1px solid #ddd;border-radius:8px;padding:12px 16px;margin:12px 0}"
        ".fake{background:#fde2e1;padding:2px 6px;border-radius:4px;margin:2px;display:inline-block}"
        ".real{background:#dceefb;padding:2px 6px;border-radius:4px;margin:2px;display:inline-block}"
        "</style></head><body>",
        f"<h1>SHAP Token Highlights ({html.escape(model_name)})</h1>",
        "<p>Red tokens push toward <b>Fake (1)</b>; blue tokens push toward <b>Real (0)</b>.</p>",
    ]
    for group_title, flag in (("10 Correct Predictions", True), ("10 Wrong Predictions", False)):
        blocks.append(f"<h2>{group_title}</h2>")
        for i, item in enumerate([e for e in explanations if e["correct"] is flag], 1):
            fake_spans = " ".join(
                f"<span class='fake'>{html.escape(t['token'])} ({t['shap']:+.3f})</span>"
                for t in item["top_fake_tokens"]
            )
            real_spans = " ".join(
                f"<span class='real'>{html.escape(t['token'])} ({t['shap']:+.3f})</span>"
                for t in item["top_real_tokens"]
            )
            blocks.append(
                f"<div class='card'><b>#{i} | True: {item['y_true']} | Pred: {item['y_pred']} "
                f"(P(Fake)={item['p_fake']:.3f})</b><br>"
                f"<p>{html.escape(item['snippet'])}...</p>"
                f"<div><b>Pushes Fake:</b> {fake_spans or 'none'}</div>"
                f"<div><b>Pushes Real:</b> {real_spans or 'none'}</div></div>"
            )
    blocks.append("</body></html>")
    out_path.write_text("\n".join(blocks), encoding="utf-8")


def main() -> None:
    """Explain 10 correct and 10 wrong test predictions with SHAP."""
    parser = argparse.ArgumentParser(description="SHAP explainability for Stage 7")
    parser.add_argument(
        "--model",
        choices=("auto", "deberta", "tfidf"),
        default="auto",
        help="Which model to explain",
    )
    args = parser.parse_args()

    data_dir = processed_dir()
    train_df = pd.read_parquet(data_dir / "train.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")

    deberta_dir = PATHS.checkpoints / "deberta_best"
    deberta_preds = PATHS.reports / "deberta_test_preds.parquet"
    tfidf_path = PATHS.checkpoints / "tfidf_logreg.joblib"

    use_deberta = args.model == "deberta" or (
        args.model == "auto" and deberta_dir.exists() and deberta_preds.exists()
    )

    if use_deberta:
        probs = pd.read_parquet(deberta_preds)["y_prob"].to_numpy()
        correct_df, wrong_df = select_examples(test_df, probs)
        samples_df = pd.concat([correct_df, wrong_df], ignore_index=True)
        explanations = explain_with_deberta(deberta_dir, samples_df)
        model_label = "DeBERTa-v3-base"
    else:
        clf = joblib.load(tfidf_path)
        probs = clf.predict_proba(test_df["full_text"])[:, 1]
        correct_df, wrong_df = select_examples(test_df, probs)
        samples_df = pd.concat([correct_df, wrong_df], ignore_index=True)
        explanations = explain_with_tfidf(tfidf_path, train_df, samples_df)
        model_label = "TF-IDF + LogReg"

    PATHS.reports.mkdir(parents=True, exist_ok=True)
    payload = {"model": model_label, "explanations": explanations}
    (PATHS.reports / "shap_explanations.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    render_html_report(
        explanations, model_label, PATHS.reports / "shap_report.html"
    )
    print(
        f"Saved {len(explanations)} SHAP explanations ({model_label}) to "
        f"{PATHS.reports / 'shap_explanations.json'} and shap_report.html"
    )


if __name__ == "__main__":
    main()

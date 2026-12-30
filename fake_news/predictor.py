"""Unified inference and top-word attribution for serving."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from fake_news.config import LABEL_NAMES, PATHS
from fake_news.data import clean_text

try:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
except ImportError:  # pragma: no cover - optional when serving TF-IDF locally
    torch = None
    AutoModelForSequenceClassification = None
    AutoTokenizer = None


@dataclass(frozen=True)
class WordContribution:
    """Single word or n-gram contribution toward Fake (+) or Real (-)."""

    word: str
    impact: float


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction returned by FastAPI and Gradio."""

    label: str
    confidence: float
    p_fake: float
    top_words: list[WordContribution]
    model: str


class FakeNewsPredictor:
    """Loads DeBERTa-v3-base (if available) or falls back to TF-IDF + LogReg."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        target = Path(model_path) if model_path else self._resolve_default_model()
        self.backend_type: str
        self.model_name: str

        if target.is_dir() and (target / "config.json").exists():
            if AutoTokenizer is None or AutoModelForSequenceClassification is None:
                raise RuntimeError("transformers/torch must be installed to load DeBERTa.")
            self.backend_type = "transformer"
            self.model_name = f"transformer:{target.name}"
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.tokenizer = AutoTokenizer.from_pretrained(str(target))
            self.model = AutoModelForSequenceClassification.from_pretrained(str(target)).to(self.device)
            self.model.eval()
        elif target.is_file() and target.suffix == ".joblib":
            self.backend_type = "tfidf"
            self.model_name = f"tfidf_logreg:{target.name}"
            self.pipeline = joblib.load(target)
        elif model_path and isinstance(model_path, str) and "/" in model_path:
            if AutoTokenizer is None or AutoModelForSequenceClassification is None:
                raise RuntimeError("transformers/torch must be installed to load HF Hub model.")
            self.backend_type = "transformer"
            self.model_name = f"hf:{model_path}"
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_path).to(self.device)
            self.model.eval()
        else:
            raise FileNotFoundError(
                f"No model artifact found at {target}. Run Stage 3 or Stage 4 first."
            )

    @staticmethod
    def _resolve_default_model() -> Path:
        env_path = os.getenv("MODEL_PATH", "").strip()
        if env_path:
            return Path(env_path)
        deberta_dir = PATHS.checkpoints / "deberta_best"
        if deberta_dir.exists():
            return deberta_dir
        return PATHS.checkpoints / "tfidf_logreg.joblib"

    def predict(self, text: str, top_k: int = 5) -> PredictionResult:
        """Clean input text, predict Real/Fake, and return top contributing words."""
        cleaned = clean_text(text)
        if not cleaned:
            raise ValueError("Input text contains no usable content after cleaning.")

        if self.backend_type == "tfidf":
            p_fake, top_words = self._predict_tfidf(cleaned, top_k=top_k)
        else:
            p_fake, top_words = self._predict_transformer(cleaned, top_k=top_k)

        pred_id = 1 if p_fake >= 0.5 else 0
        confidence = p_fake if pred_id == 1 else 1.0 - p_fake
        return PredictionResult(
            label=LABEL_NAMES[pred_id],
            confidence=round(float(confidence), 4),
            p_fake=round(float(p_fake), 4),
            top_words=top_words,
            model=self.model_name,
        )

    def _predict_tfidf(self, text: str, top_k: int) -> tuple[float, list[WordContribution]]:
        vec = self.pipeline.named_steps["tfidf"]
        clf = self.pipeline.named_steps["clf"]
        x = vec.transform([text])
        p_fake = float(clf.predict_proba(x)[0, 1])

        row = x.toarray().ravel()
        coefs = clf.coef_[0]
        names = vec.get_feature_names_out()
        present_idx = np.where(row > 0)[0]
        scored = [
            WordContribution(word=str(names[i]), impact=round(float(row[i] * coefs[i]), 4))
            for i in present_idx
        ]
        scored.sort(key=lambda item: abs(item.impact), reverse=True)
        return p_fake, scored[:top_k]

    def _predict_transformer(self, text: str, top_k: int) -> tuple[float, list[WordContribution]]:
        assert torch is not None
        p_fake = self._score_batch([text])[0]
        words = text.split()[:30]
        if len(words) <= 1:
            return p_fake, []

        # Simple leave-one-word-out occlusion on the leading tokens.
        masked_texts = [" ".join(words[:i] + words[i + 1 :]) for i in range(len(words))]
        masked_probs = self._score_batch(masked_texts)
        contribs: list[WordContribution] = []
        seen: set[str] = set()
        for word, m_prob in zip(words, masked_probs):
            key = word.lower().strip(".,!?;:\"'()")
            if not key or key in seen:
                continue
            seen.add(key)
            contribs.append(WordContribution(word=word, impact=round(float(p_fake - m_prob), 4)))
        contribs.sort(key=lambda item: abs(item.impact), reverse=True)
        return p_fake, contribs[:top_k]

    def _score_batch(self, texts: list[str]) -> list[float]:
        assert torch is not None
        enc: dict[str, Any] = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            logits = self.model(**enc).logits
            probs = torch.softmax(logits.float(), dim=-1)[:, 1]
        return [float(p) for p in probs.cpu().tolist()]

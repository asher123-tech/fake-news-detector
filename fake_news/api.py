"""Stage 8: FastAPI serving endpoint for fake-news-detector."""

from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from fake_news.predictor import FakeNewsPredictor

DISCLAIMER = (
    "Classifies stylistic and linguistic patterns from training news corpora; "
    "not a factual verification system or fact-checker."
)

app = FastAPI(
    title="fake-news-detector API",
    version="0.1.0",
    description="Transformer & baseline fake news classifier with word attributions.",
)


class PredictRequest(BaseModel):
    """Request payload containing the article headline/body text."""

    text: str = Field(..., min_length=10, description="News headline or article text")
    top_k: int = Field(default=5, ge=1, le=15, description="Number of top words to return")

    @field_validator("text")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        if len(value.strip()) < 10:
            raise ValueError("text must contain at least 10 non-whitespace characters.")
        return value


class WordImpactOut(BaseModel):
    """Word-level contribution score (+ pushes Fake, - pushes Real)."""

    word: str
    impact: float


class PredictResponse(BaseModel):
    """Prediction response with label, confidence, top words, and disclaimer."""

    label: str
    confidence: float
    p_fake: float
    top_words: list[WordImpactOut]
    model: str
    disclaimer: str = DISCLAIMER


@lru_cache(maxsize=1)
def get_predictor() -> FakeNewsPredictor:
    """Lazily load and cache the active model predictor."""
    return FakeNewsPredictor()


@app.get("/health")
def health() -> dict[str, str]:
    """Return service health and active model backend."""
    predictor = get_predictor()
    return {"status": "ok", "model": predictor.model_name}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    """Classify news text as Real or Fake and explain top contributing words."""
    predictor = get_predictor()
    try:
        result = predictor.predict(payload.text, top_k=payload.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return PredictResponse(
        label=result.label,
        confidence=result.confidence,
        p_fake=result.p_fake,
        top_words=[WordImpactOut(word=w.word, impact=w.impact) for w in result.top_words],
        model=result.model,
    )

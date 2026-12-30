"""Stage 8: Pytest suite for cleaning, metrics, and FastAPI serving."""

from __future__ import annotations

from fastapi.testclient import TestClient

from fake_news.api import app
from fake_news.data import clean_text
from fake_news.metrics import compute_binary_metrics
from fake_news.ui import build_demo, classify_text
from scripts.publish_hf import render_model_card


def test_clean_text_removes_giveaways_and_urls() -> None:
    """Wire datelines, publisher tags, video markers, and URLs should be stripped."""
    raw = (
        "WASHINGTON (Reuters) - Officials spoke Monday. "
        "[VIDEO] Read more: https://example.com/news - Breitbart"
    )
    cleaned = clean_text(raw)
    assert "Reuters" not in cleaned
    assert "Breitbart" not in cleaned
    assert "https://" not in cleaned
    assert "[VIDEO]" not in cleaned
    assert "Officials spoke Monday." in cleaned


def test_compute_binary_metrics() -> None:
    """Binary metrics helper should compute exact accuracy, F1, and ROC-AUC."""
    metrics = compute_binary_metrics(
        y_true=[0, 0, 1, 1],
        y_pred=[0, 1, 1, 1],
        y_prob=[0.1, 0.6, 0.8, 0.9],
    )
    assert metrics["accuracy"] == 0.75
    assert metrics["f1"] == 0.8
    assert metrics["roc_auc"] == 1.0


def test_api_health_and_predict() -> None:
    """FastAPI /health and /predict should return valid schema and top words."""
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    resp = client.post(
        "/predict",
        json={
            "text": (
                "Lawmakers met on Thursday to review the infrastructure budget "
                "and said a Senate vote is expected next week."
            ),
            "top_k": 4,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["label"] in {"Real", "Fake"}
    assert 0.5 <= body["confidence"] <= 1.0
    assert 0.0 <= body["p_fake"] <= 1.0
    assert len(body["top_words"]) <= 4
    assert len(body["top_words"]) > 0
    assert "not a factual verification" in body["disclaimer"].lower()


def test_api_rejects_blank_text() -> None:
    """Blank or overly short input should fail validation with HTTP 422."""
    client = TestClient(app)
    resp = client.post("/predict", json={"text": "   too short"})
    assert resp.status_code == 422


def test_gradio_demo_and_handler() -> None:
    """Gradio demo builds cleanly and returns formatted probabilities and words."""
    demo = build_demo()
    assert demo is not None
    summary, probs, table, disclaimer = classify_text(
        "BOMBSHELL! Secret leaked video shocks reporters tonight!"
    )
    assert "confidence" in summary
    assert set(probs.keys()) == {"Real", "Fake"}
    assert len(table) > 0
    assert "not a factual verification" in disclaimer.lower()


def test_model_card_includes_disclaimer() -> None:
    """Model card must warn users that the classifier is not a fact-checker."""
    card = render_model_card("demo-user/fake-news-deberta")
    assert "not a fact-checker" in card.lower()
    assert "davanstrien/WELFake" in card
    assert "tasksource/liar" in card

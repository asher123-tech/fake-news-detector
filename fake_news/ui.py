"""Stage 8: Gradio web demo for fake-news-detector."""

from __future__ import annotations

import gradio as gr

from fake_news.api import DISCLAIMER, get_predictor

EXAMPLES = [
    [
        "Senate Committee Debates Infrastructure Spending Bill\n\n"
        "Lawmakers met on Thursday to review amendments to the transportation bill, "
        "citing updated budget projections from nonpartisan analysts."
    ],
    [
        "BOMBSHELL! Secret Email Leaks Exposed Tonight\n\n"
        "Insider sources reveal shocking cover-up that mainstream media refuses to "
        "report! Watch before this gets deleted!"
    ],
]


def classify_text(text: str) -> tuple[str, dict[str, float], list[list], str]:
    """Run prediction for Gradio UI and format label, probabilities, and top words."""
    if not text or len(text.strip()) < 10:
        return "Invalid input (enter at least 10 characters)", {}, [], DISCLAIMER

    predictor = get_predictor()
    result = predictor.predict(text, top_k=8)
    probs = {
        "Real": round(1.0 - result.p_fake, 4),
        "Fake": result.p_fake,
    }
    words_table = [
        [w.word, f"{w.impact:+.4f}", "Fake" if w.impact > 0 else "Real"]
        for w in result.top_words
    ]
    summary = f"{result.label} ({result.confidence:.1%} confidence) — `{result.model}`"
    return summary, probs, words_table, DISCLAIMER


def build_demo() -> gr.Interface:
    """Create the Gradio Interface."""
    return gr.Interface(
        fn=classify_text,
        inputs=gr.Textbox(
            lines=8,
            label="News Headline / Article Text",
            placeholder="Paste a news headline or article body...",
        ),
        outputs=[
            gr.Textbox(label="Prediction"),
            gr.Label(num_top_classes=2, label="Class Probabilities"),
            gr.Dataframe(
                headers=["Word / N-gram", "Impact (+Fake / -Real)", "Direction"],
                label="Top Contributing Words",
            ),
            gr.Textbox(label="Disclaimer"),
        ],
        examples=EXAMPLES,
        title="fake-news-detector",
        description=(
            "Classifies news articles as Real or Fake with word-level attributions. "
            "Not a fact-checker."
        ),
    )


if __name__ == "__main__":
    demo = build_demo()
    demo.launch(server_name="0.0.0.0", server_port=7860)

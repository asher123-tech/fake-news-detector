"""Dataset loading, leakage/giveaway cleaning, and splitting utilities."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

from fake_news.config import PATHS, RANDOM_SEED

# Exact Hugging Face Hub dataset IDs used in this project.
WELFAKE_DATASET_ID: str = "davanstrien/WELFake"
LIAR_DATASET_ID: str = "tasksource/liar"

# In tasksource/liar, label IDs correspond to:
# 0: false, 1: half-true, 2: mostly-true, 3: true, 4: barely-true, 5: pants-fire
LIAR_ID_TO_NAME: dict[int, str] = {
    0: "false",
    1: "half-true",
    2: "mostly-true",
    3: "true",
    4: "barely-true",
    5: "pants-fire",
}
LIAR_REAL_NAMES: set[str] = {"true", "mostly-true", "half-true"}
LIAR_FAKE_NAMES: set[str] = {"barely-true", "false", "pants-fire"}

# Regex patterns for source giveaways and corpus-specific boilerplate.
_DATELINE_RE = re.compile(
    r"^\s*(?:[A-Z][A-Za-z.\s,/&-]{1,40}\s*)?\((?:Reuters|AP|AFP|UPI)\)\s*[-–—:]?\s*",
    flags=re.MULTILINE,
)
_GIVEAWAY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\s*[-–—|]\s*(?:Breitbart|The New York Times|New York Times)\s*$", flags=re.IGNORECASE),
    re.compile(r"\((?:Reuters|AP|AFP|UPI)\)", flags=re.IGNORECASE),
    re.compile(r"\b(?:Reuters|Breitbart|21st Century Wire|21WIRE|Associated Press|New York Times)\b", flags=re.IGNORECASE),
    re.compile(r"\[(?:VIDEO|WATCH|AUDIO|IMAGE)\]", flags=re.IGNORECASE),
    re.compile(r"\((?:VIDEO|WATCH)\)", flags=re.IGNORECASE),
    re.compile(r"(?:Featured\s+)?image\s+via\s+[^\n.]{0,80}", flags=re.IGNORECASE),
    re.compile(r"\bGetty\s+Images\b", flags=re.IGNORECASE),
    re.compile(r"\bREAD\s+MORE\s*:\s*", flags=re.IGNORECASE),
    re.compile(r"https?://\S+|www\.\S+|pic\.twitter\.com/\S+", flags=re.IGNORECASE),
)
_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Strip wire datelines, source giveaways, URLs, and extra whitespace."""
    cleaned = _DATELINE_RE.sub("", text)
    for pattern in _GIVEAWAY_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def combine_title_and_text(title: str, text: str) -> str:
    """Join non-empty headline and article body into one input string."""
    title_clean = title.strip()
    text_clean = text.strip()
    if title_clean and text_clean:
        return f"{title_clean}\n\n{text_clean}"
    return title_clean or text_clean


def load_raw_welfake() -> pd.DataFrame:
    """Load davanstrien/WELFake with verified binary labels (0=Real, 1=Fake)."""
    ds = load_dataset(WELFAKE_DATASET_ID, split="train")
    df = ds.to_pandas()[["title", "text", "label"]].copy()
    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    df["label"] = df["label"].astype(int)
    df["full_text"] = [
        combine_title_and_text(t, b) for t, b in zip(df["title"], df["text"])
    ]
    return df


def clean_welfake(
    df: pd.DataFrame,
    min_chars: int = 30,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove empty/short rows, source giveaways, and duplicate articles."""
    raw_rows = len(df)
    work = df.copy()

    # Strip giveaways from title and body separately before combining.
    work["title"] = work["title"].map(clean_text)
    work["text"] = work["text"].map(clean_text)
    work["full_text"] = [
        combine_title_and_text(t, b) for t, b in zip(work["title"], work["text"])
    ]

    # Drop missing or near-empty bodies after cleaning.
    work = work[work["text"].str.len() >= min_chars].copy()
    after_short = len(work)

    # Deduplicate on normalized article body and combined text to prevent leakage.
    work["_dedup_body"] = work["text"].str.lower().str.strip()
    work = work.drop_duplicates(subset=["_dedup_body"], keep="first")
    work = work.drop_duplicates(subset=["full_text"], keep="first")
    work = work.drop(columns=["_dedup_body"]).reset_index(drop=True)

    counts = work["label"].value_counts().to_dict()
    stats = {
        "raw_rows": raw_rows,
        "dropped_short": raw_rows - after_short,
        "dropped_duplicates": after_short - len(work),
        "clean_rows": len(work),
        "real_count": int(counts.get(0, 0)),
        "fake_count": int(counts.get(1, 0)),
    }
    return work, stats


def split_welfake(
    df: pd.DataFrame,
    val_size: float = 0.1,
    test_size: float = 0.1,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create stratified train / validation / test splits."""
    train_df, temp_df = train_test_split(
        df,
        test_size=val_size + test_size,
        random_state=seed,
        stratify=df["label"],
    )
    relative_test = test_size / (val_size + test_size)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test,
        random_state=seed,
        stratify=temp_df["label"],
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def load_liar_test(apply_cleaning: bool = True) -> pd.DataFrame:
    """Load the official LIAR test split mapped to binary labels (0=Real, 1=Fake)."""
    ds = load_dataset(LIAR_DATASET_ID, split="test")
    df = ds.to_pandas()[["statement", "label"]].copy()
    df["raw_label"] = df["label"].astype(int).map(LIAR_ID_TO_NAME)
    df["label"] = df["raw_label"].map(
        lambda name: 0 if name in LIAR_REAL_NAMES else 1
    )
    df["full_text"] = df["statement"].fillna("").astype(str)
    if apply_cleaning:
        df["full_text"] = df["full_text"].map(clean_text)
    df = df[df["full_text"].str.len() > 0].reset_index(drop=True)
    return df[["full_text", "label", "raw_label"]]


def processed_dir(base_dir: Path | None = None) -> Path:
    """Return directory for cleaned parquet splits, creating it if needed."""
    target = (base_dir or PATHS.data) / "processed"
    target.mkdir(parents=True, exist_ok=True)
    return target

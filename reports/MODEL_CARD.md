---
language:
- en
license: mit
base_model: microsoft/deberta-v3-base
datasets:
- davanstrien/WELFake
- tasksource/liar
tags:
- text-classification
- fake-news-detection
- deberta-v3
pipeline_tag: text-classification
---

# your-username/fake-news-deberta

Fine-tuned `microsoft/deberta-v3-base` binary classifier (`0 = Real`, `1 = Fake`) trained on cleaned news articles from `davanstrien/WELFake`.

## Important Disclaimer: Not a Fact-Checker

> **This model is NOT a fact-checker.** It classifies linguistic, structural, and stylistic patterns learned from its training corpus (`davanstrien/WELFake`). It does not verify claims against external evidence or knowledge bases. A false claim written in neutral journalistic prose can be predicted as `Real`, and a true opinion piece or short political claim can be predicted as `Fake`.

## Training Data & Leakage Mitigation

- **Training corpus:** `davanstrien/WELFake` (72,134 raw rows -> 62,528 cleaned articles after removing 1,021 short texts, 8,585 duplicate bodies, wire datelines such as `(Reuters)`, publisher tags like `Breitbart`, `[VIDEO]` markers, photo credits, and URLs).
- **Splits:** Stratified 80/10/10 (`train=50,022`, `val=6,253`, `test=6,253`) with zero text overlap.
- **Cross-dataset test:** `tasksource/liar` test split (`1,283` short PolitiFact statements; `true`/`mostly-true`/`half-true` -> `Real`, `barely-true`/`false`/`pants-fire` -> `Fake`).

## Evaluation

| Model | Split | Accuracy | F1 | ROC-AUC | Brier | Confusion Matrix [[TN, FP], [FN, TP]] |
| --- | --- | --- | --- | --- | --- | --- |
| TF-IDF + LogReg | WELFake (In-Domain) | 0.9485 | 0.9425 | 0.9883 | 0.0419 | [[3291, 171], [151, 2640]] |
| TF-IDF + LogReg | LIAR (Cross-Dataset) | 0.4560 | 0.5780 | 0.5289 | 0.3479 | [[107, 620], [78, 478]] |

## Usage

```python
from transformers import pipeline

clf = pipeline("text-classification", model="your-username/fake-news-deberta")
print(clf("Senate lawmakers met Thursday to debate the transportation budget."))
```

## Limitations & Risks

- Strong domain shift when moving from multi-paragraph news articles (WELFake) to short spoken claims (LIAR).
- Sensitive to opinion/commentary writing styles and corpus-era entities (e.g., 2016 election vocabulary).
- Should never be used for automated content moderation or truth adjudication without human review.

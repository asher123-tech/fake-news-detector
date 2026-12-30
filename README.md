# fake-news-detector

A modern transformer-based fake news classifier (`microsoft/deberta-v3-base` and LoRA-tuned `Qwen/Qwen2.5-1.5B`) benchmarked against classic and LLM baselines, evaluated honestly across both **in-domain news articles** and **out-of-domain political statements**.

> **Disclaimer:** This system classifies **linguistic and stylistic patterns** learned from its training corpus (`davanstrien/WELFake`). It is **not a fact-checker** and does not verify claims against external evidence or knowledge bases.

## Architecture

The project is structured as a modular, four-layer ML pipeline so data preparation, model training, honest evaluation, and API serving share one codebase (`fake_news/`) without duplicated preprocessing or metric logic.

```mermaid
flowchart LR
    subgraph Data["1. Data & Leakage Hygiene"]
        WF["davanstrien/WELFake\n(72,134 articles)"] --> CL["clean_text & dedup\n(fake_news/data.py)"]
        LR["tasksource/liar\n(1,283 claims)"] --> CL
        CL --> PQ["data/processed/\ntrain / val / test / liar_test"]
    end

    subgraph Train["2. Models & Experiment Tracking"]
        PQ --> BL["Baselines\nMajority / TF-IDF+LogReg / Gemini"]
        PQ --> DB["DeBERTa-v3-base\n(3 runs via Trainer)"]
        PQ --> QW["Qwen2.5-1.5B\n(LoRA SEQ_CLS via PEFT)"]
        DB --> ML["MLflow (./mlruns)"]
        QW --> ML
    end

    subgraph Eval["3. Evaluation & Explainability"]
        BL & DB & QW --> EV["scripts/evaluate.py\nAcc, F1, ROC-AUC, Calibration"]
        BL & DB --> SH["scripts/explain_shap.py\nSHAP Token Highlights"]
        EV --> FIG["reports/figures/\nCM, ROC, Calibration Plots"]
    end

    subgraph Serve["4. Serving & Release"]
        CK["checkpoints/\n(deberta_best or tfidf_logreg)"] --> PR["FakeNewsPredictor\n(fake_news/predictor.py)"]
        PR --> API["FastAPI (/health, /predict)\nfake_news/api.py"]
        PR --> UI["Gradio Demo\nfake_news/ui.py"]
        API --> DK["Dockerfile (port 8000)"]
        CK --> HF["Hugging Face Hub\n(scripts/publish_hf.py)"]
    end
```

### Architecture Layers & Design Choices

1. **Shared Core Package (`fake_news/`):**
   - [`config.py`](fake_news/config.py): Centralizes filesystem paths (`PATHS`), `RANDOM_SEED = 42`, and verified label mapping `LABEL_NAMES = {0: "Real", 1: "Fake"}`.
   - [`data.py`](fake_news/data.py): Single source of truth for preprocessing (`clean_text`) used identically during training, evaluation, and live API/UI serving so inference applies the exact same giveaway stripping as training.
   - [`metrics.py`](fake_news/metrics.py): Computes accuracy, precision, recall, F1, and ROC-AUC consistently across sklearn baselines, Hugging Face `Trainer`, and post-hoc evaluation.
   - [`modeling.py`](fake_news/modeling.py): Shared HF dataset tokenization (`df_to_hf_dataset`), version-safe `Trainer` wrapper (`make_trainer` supporting `transformers` 4.x/5.x), and batched `predict_probabilities`.
2. **Training & Experimentation (`scripts/` & `notebooks/train_colab.ipynb`):**
   - **Data Hygiene (`prepare_data.py`):** Drops short bodies (`< 30` chars), removes duplicate bodies before splitting (`0` train/test overlap), strips wire datelines (`(Reuters)`, `(AP)`), publisher tags (`Breitbart`, `21WIRE`), `[VIDEO]` tags, photo credits, and URLs.
   - **Baselines (`baselines.py`, `baseline_gemini.py`):** Benchmarks Majority Class, TF-IDF bigrams + Logistic Regression, and a rate-limited Gemini zero-shot classifier (`google-genai`) on a deterministic 200-sample slice (`test_200.parquet`).
   - **DeBERTa-v3-base (`train_deberta.py`):** Sweeps sequence length (`256` vs. `512`), learning rate (`2e-5` vs. `3e-5`), and epochs (`2` vs. `3`) with `bf16`/`fp16` precision, logs every run to MLflow, and saves the best validation-F1 checkpoint to `checkpoints/deberta_best/`.
   - **Qwen2.5-1.5B LoRA (`train_qwen_lora.py`, `compare_models.py`):** Attaches `peft` LoRA adapters (`TaskType.SEQ_CLS`, `r=16`, `q/k/v/o_proj`) with gradient checkpointing (`enable_input_require_grads()`) so it fits on a free 15–16 GB Colab T4 GPU, then compares F1, parameter count, disk footprint, and throughput (`samples/sec`) against DeBERTa.
3. **Evaluation & Explainability (`evaluate.py`, `explain_shap.py`):**
   - Evaluates every model both **in-domain** (`WELFake test`) and **out-of-domain** (`LIAR test`), computing Brier scores, calibration curves, ROC curves, and confusion matrices.
   - Runs SHAP (`LinearExplainer` for TF-IDF; `shap.maskers.Text` Partition SHAP for DeBERTa) on 10 correct and 10 wrong test predictions to surface failure modes in [`reports/error_analysis.md`](reports/error_analysis.md).
4. **Serving & Packaging (`predictor.py`, `api.py`, `ui.py`, `Dockerfile`, `tests/`):**
   - `FakeNewsPredictor` automatically loads `checkpoints/deberta_best/` (or a `MODEL_PATH` / HF Hub repo ID) and falls back cleanly to `checkpoints/tfidf_logreg.joblib` locally when no GPU checkpoint is present.
   - FastAPI (`POST /predict`) returns `label`, `confidence`, `p_fake`, `top_words` (exact `tfidf * coef` for linear models; leave-one-word-out occlusion for transformers), `model`, and a non-fact-checker `disclaimer`.
   - Gradio (`fake_news/ui.py`) provides an interactive browser UI, and `Dockerfile` packages the FastAPI service on port `8000`.

## Project Structure

```text
fake-news-detector/
├── fake_news/
│   ├── __init__.py         # Package metadata
│   ├── config.py           # Paths, RANDOM_SEED=42, LABEL_NAMES={0: Real, 1: Fake}
│   ├── data.py             # Dataset loading, giveaway/dedup cleaning, stratified splits
│   ├── metrics.py          # Shared binary classification metrics
│   ├── modeling.py         # HF tokenization, Trainer helper, batched inference
│   ├── predictor.py        # Unified serving predictor (DeBERTa or TF-IDF fallback)
│   ├── api.py              # FastAPI /health and /predict endpoints
│   └── ui.py               # Gradio interactive web demo
├── scripts/
│   ├── prepare_data.py     # Stage 2: clean WELFake & LIAR, before/after probe
│   ├── baselines.py        # Stage 3: Majority class & TF-IDF + Logistic Regression
│   ├── baseline_gemini.py  # Stage 3: rate-limited Gemini zero-shot on 200 samples
│   ├── train_deberta.py    # Stage 4: 3 MLflow-tracked DeBERTa-v3-base runs
│   ├── train_qwen_lora.py  # Stage 5: LoRA fine-tuning on Qwen2.5-1.5B
│   ├── compare_models.py   # Stage 5: DeBERTa vs. Qwen LoRA comparison table
│   ├── evaluate.py         # Stage 6: metrics, confusion matrices, ROC & calibration plots
│   ├── explain_shap.py     # Stage 7: SHAP highlights for 10 correct & 10 wrong examples
│   └── publish_hf.py       # Stage 9: generate model card & upload to HF Hub
├── notebooks/
│   └── train_colab.ipynb   # Colab/Kaggle-ready GPU training & evaluation notebook
├── reports/
│   ├── figures/            # Confusion matrices, ROC curves, calibration curves
│   ├── error_analysis.md   # Plain-language error analysis from SHAP examples
│   ├── shap_report.html    # Interactive token highlights for 20 test examples
│   └── MODEL_CARD.md       # Hugging Face model card preview
├── tests/
│   └── test_app.py         # Pytest suite (cleaning, metrics, FastAPI, Gradio, card)
├── Dockerfile              # Container image for FastAPI serving
├── requirements.txt        # Python dependencies
└── .env.example            # Template for GEMINI_API_KEY and HF_TOKEN
```

## Datasets & Leakage Mitigation (Stage 2)

- **In-Domain Training / Test:** [`davanstrien/WELFake`](https://huggingface.co/datasets/davanstrien/WELFake) (news headlines + full article bodies; verified row inspection showed `0 = Real` and `1 = Fake`).
- **Cross-Dataset Test:** [`tasksource/liar`](https://huggingface.co/datasets/tasksource/liar) (`test` split, `1,283` short PolitiFact statements; `true`/`mostly-true`/`half-true` mapped to `0 = Real`, `barely-true`/`false`/`pants-fire` mapped to `1 = Fake`).
- **Cleaning Impact:** Stripped wire datelines (`WASHINGTON (Reuters) -`), publisher tags (`Reuters`, `Breitbart`, `21WIRE`, `The New York Times`), `[VIDEO]` tags, `Featured image via ...` / `Getty Images` credits, `READ MORE:` prompts, and URLs, and removed `1,021` short articles + `8,585` duplicate bodies (`72,134 → 62,528` clean articles: `train=50,022`, `val=6,253`, `test=6,253` with `0` train/test overlap).
  - TF-IDF probe **before cleaning:** `Accuracy = 0.9462`, `F1 = 0.9480`
  - TF-IDF probe **after cleaning:** `Accuracy = 0.9304`, `F1 = 0.9222`

## Results: In-Domain (WELFake) vs. Cross-Dataset (LIAR)

*(Only observed script outputs are reported below. GPU transformer runs and Gemini zero-shot are pending Colab GPU execution / `.env` API key.)*

| Model | WELFake Acc | WELFake F1 | WELFake AUC | LIAR Acc | LIAR F1 | LIAR AUC | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Majority Class (`Real`) | `0.5537` | `0.0000` | `0.5000` | `0.5666` | `0.0000` | `0.5000` | Always predicts class `0` |
| TF-IDF + LogReg | `0.9485` | `0.9425` | `0.9883` | `0.4560` | `0.5780` | `0.5289` | Strong in-domain; collapses on LIAR |
| Gemini Zero-Shot (200 slice) | *Pending* | *Pending* | — | — | — | — | Set `GEMINI_API_KEY` in `.env` |
| DeBERTa-v3-base (best of 3) | *Pending GPU* | *Pending GPU* | *Pending GPU* | *Pending GPU* | *Pending GPU* | *Pending GPU* | Run `notebooks/train_colab.ipynb` |
| Qwen2.5-1.5B (LoRA `r=16`) | *Pending GPU* | *Pending GPU* | *Pending GPU* | *Pending GPU* | *Pending GPU* | *Pending GPU* | Run `notebooks/train_colab.ipynb` |

## Evaluation Plots & Explainability

| Confusion Matrices | ROC Curves | Calibration Curves |
| --- | --- | --- |
| ![Confusion Matrices](reports/figures/confusion_matrices.png) | ![ROC Curves](reports/figures/roc_curves.png) | ![Calibration Curves](reports/figures/calibration_curves.png) |

- On **WELFake** (in-domain), `TF-IDF + LogReg` is well calibrated (`Brier = 0.0419`, confusion matrix `[[3291, 171], [151, 2640]]`).
- On **LIAR** (cross-dataset), `TF-IDF + LogReg` flags `85.3%` of Real political statements as Fake (`[[107, 620], [78, 478]]`) and becomes severely miscalibrated (`Brier = 0.3479`).
- See [reports/error_analysis.md](reports/error_analysis.md) and [reports/shap_report.html](reports/shap_report.html) for the 20 SHAP-explained examples (`10` correct, `10` wrong).

## Limitations

1. **Style detector, not factual verification:** Even after removing explicit source giveaways, the classifier separates *editorial writing style* (formal wire attribution like `said`, weekday datelines, and third-person reporting vs. sensationalist clickbait like `breaking`, `bombshell`, `watch`) rather than checking factual truth.
2. **Severe cross-dataset domain shift:** Moving from multi-paragraph WELFake news articles to single-sentence PolitiFact claims (`LIAR`) drops `TF-IDF + LogReg` accuracy from `94.85%` to `45.60%` (`0.5289` ROC-AUC — worse than majority class `56.66%`).
3. **False positives on opinion prose & word sense ambiguity:** SHAP analysis showed real commentary pieces and phrases like `"Judicial Watch"` (`watch: +0.7095`) get flagged as Fake.
4. **False negatives on reposted wire prose:** Fake-labeled pages that quote or embed mainstream reporting (`said`, `friday`, `percent`, `senate`) look stylistically Real (`p_fake = 0.015–0.034`).
5. **Residual corpus artifacts:** Some fake articles still contain standalone `"Featured image"` without `"via"`, and 2016-era temporal markers (`2016`, `october`, `november`, `hillary`) carry strong weight.

## Quickstart

```bash
# 1. Local setup
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# 2. Data & baselines
python -m scripts.prepare_data
python -m scripts.baselines
python -m scripts.baseline_gemini   # requires GEMINI_API_KEY in .env

# 3. GPU training (run notebooks/train_colab.ipynb on Colab/Kaggle, then run Stage 6 & 7)
python -m scripts.train_deberta
python -m scripts.train_qwen_lora
python -m scripts.compare_models
python -m scripts.evaluate
python -m scripts.explain_shap --model deberta

# 4. Serve API / Gradio UI / Tests / Docker
uvicorn fake_news.api:app --reload
python -m fake_news.ui
pytest -v
docker build -t fake-news-detector . && docker run -p 8000:8000 fake-news-detector

# 5. Publish to Hugging Face Hub (requires HF_TOKEN)
python -m scripts.publish_hf --repo-id <your-username>/fake-news-deberta
```

## Pipeline Checklist

- [x] **Stage 1:** Project setup, dependencies, `.gitignore`, README skeleton
- [x] **Stage 2:** Dataset selection, deduplication, leakage/giveaway removal (`davanstrien/WELFake` & `tasksource/liar`)
- [x] **Stage 3:** Baselines (Majority, TF-IDF + Logistic Regression; Gemini zero-shot script ready for `.env` key)
- [x] **Stage 4:** Fine-tune `DeBERTa-v3-base` (3 MLflow experiments + Colab notebook; awaiting GPU run)
- [x] **Stage 5:** LoRA fine-tune `Qwen2.5-1.5B` & compare with DeBERTa (script + notebook; awaiting GPU run)
- [x] **Stage 6:** In-domain vs. cross-dataset evaluation, confusion matrices, ROC & calibration curves
- [x] **Stage 7:** SHAP explainability (10 correct & 10 wrong) & plain-language error analysis
- [x] **Stage 8:** FastAPI `/predict`, Gradio demo, Dockerfile, `pytest` suite
- [x] **Stage 9:** Hugging Face Hub upload script & `"not a fact-checker"` model card
- [x] **Stage 10:** Final README with results table, plots, and limitations

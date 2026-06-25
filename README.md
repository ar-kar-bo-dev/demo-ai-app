# Fake News Detector — Demo App

Streamlit web application for classifying news articles as **REAL** or **FAKE**. Part of the CST-3121 group project on AI-powered misinformation detection.

This guide is for someone who did not build the project but needs to run the demo locally.

> **Disclaimer:** Academic demo only. Do not use as a sole fact-checker. Results can be wrong. The training dataset is US-politics-heavy and may not generalize to other sources or topics.

## What this app does

1. Accepts a news article **title** and **body** (or a built-in sample article).
2. Cleans the text using the same preprocessing as training ([`preprocessing.py`](preprocessing.py)).
3. Classifies the article with one of the trained models.
4. Shows the prediction (**REAL** / **FAKE**), confidence score, and probability breakdown.

### Supported models

| Model | Approx. accuracy | Evaluation split | Required artifact |
|-------|------------------|------------------|-----------------|
| Logistic Regression | 93.2% | Test | `logistic_regression_model.joblib` |
| Linear SVM | 90.6% | Validation | `linear_svm_model.joblib` |
| DistilBERT (optional) | 96.8% | Test | `distilbert-best/model.safetensors` |

All classical models also require `tfidf_vectorizer.joblib`.

## Prerequisites

- **Python 3.10+** (3.11 or 3.12 recommended)
- A clone of the **full** `ai-model-training` repository — not the `demo-app/` folder alone
- Pre-trained model files in `outputs/models/` (see below)
- ~100 MB disk for classical models; ~500 MB additional if DistilBERT is enabled

## Quick start

```mermaid
flowchart TD
  clone[Clone full repo] --> venv[Create venv and pip install]
  venv --> artifacts{Model files exist?}
  artifacts -->|No| notebook03[Run notebook 03]
  notebook03 --> run["streamlit run demo-app/app.py"]
  artifacts -->|Yes| run
  run --> browser[Open localhost:8501]
```

## One-time setup

Run all commands from the **project root** (`ai-model-training/`), not from inside `demo-app/`.

```bash
# 1. Clone the repository (if you have not already)
git clone <repository-url>
cd ai-model-training

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

Key packages: `streamlit`, `scikit-learn`, `joblib`, `pandas`, `numpy`. DistilBERT additionally uses `torch` and `transformers` (already listed in `requirements.txt`).

## Prepare model artifacts (required)

The demo app **does not train models on startup**. It loads pre-saved files from `outputs/models/`. If these files are missing, the app will fail with a `FileNotFoundError`.

### Required files

| File | Purpose |
|------|---------|
| `outputs/models/tfidf_vectorizer.joblib` | TF-IDF feature extraction |
| `outputs/models/logistic_regression_model.joblib` | Logistic Regression classifier |
| `outputs/models/linear_svm_model.joblib` | Calibrated Linear SVM classifier |

### Option A — Generate models yourself (recommended)

Run the training notebooks in order:

1. **[`notebooks/01_data_preprocessing.ipynb`](../notebooks/01_data_preprocessing.ipynb)**  
   Produces cleaned data and train/val/test splits in `outputs/data/`.

2. **[`notebooks/03_tfidf_sklearn_lr_svm.ipynb`](../notebooks/03_tfidf_sklearn_lr_svm.ipynb)**  
   Trains Logistic Regression and Linear SVM, then saves the three `.joblib` files above.

   > **Note:** Notebook 02 (`02_tfidf_sklearn_lr_rf.ipynb`) also saves a vectorizer and Logistic Regression model, but it saves a Random Forest model instead of Linear SVM. Use notebook 03 for the demo app.

Open Jupyter from the project root:

```bash
jupyter notebook notebooks/01_data_preprocessing.ipynb
jupyter notebook notebooks/03_tfidf_sklearn_lr_svm.ipynb
```

Run every cell in each notebook, including the final cells that call `joblib.dump(...)`.

### Option B — Copy artifacts from a teammate

Ask a team member for the three `.joblib` files and place them in `outputs/models/`.

### Verify artifacts

```bash
ls outputs/models/tfidf_vectorizer.joblib
ls outputs/models/logistic_regression_model.joblib
ls outputs/models/linear_svm_model.joblib
```

All three commands should print a file path without error.

## Run the app

From the project root, with your virtual environment activated:

```bash
streamlit run demo-app/app.py
```

Streamlit prints a local URL when ready:

```
Local URL: http://localhost:8501
```

Open that URL in your browser.

- **Stop the server:** press `Ctrl+C` in the terminal.
- **Change port** (if 8501 is already in use):

  ```bash
  streamlit run demo-app/app.py --server.port 8502
  ```

### Why run from the project root?

[`app.py`](app.py) resolves model paths relative to the repository root:

```python
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"
```

Running `streamlit run app.py` from inside `demo-app/` will look for models in the wrong location.

## How to use the UI

1. **Model** — Select Logistic Regression, Linear SVM, or DistilBERT (if available) from the dropdown. Reported accuracy is shown below the selector.
2. **Try a sample article** — Pick a pre-loaded REAL or FAKE article from the test set ([`samples.py`](samples.py)). Title and body fields fill automatically.
3. **Article title / Article text** — Or enter your own title and body manually.
4. **Analyze** — Click the button to run inference.
5. **Results** — View the prediction, confidence percentage, and an expandable probability breakdown (REAL vs FAKE).
6. **Sample comparison** — When using a built-in sample, the known label is shown so you can compare against the model output.

**Tips:**

- Very short article text (< 20 characters) triggers a reliability warning.
- At least a title or body is required.
- The sidebar explains how each model works, known limitations, and the academic-use disclaimer.

## Optional: enable DistilBERT

DistilBERT appears in the model dropdown only when this file exists:

```
outputs/models/distilbert-best/model.safetensors
```

To produce it:

1. Complete notebook 01 (data preprocessing).
2. Run **[`notebooks/04_distilbert_finetuning.ipynb`](../notebooks/04_distilbert_finetuning.ipynb)** (GPU recommended; can take significant time on CPU).
3. Restart the Streamlit app.

**First DistilBERT prediction on CPU** may take 10–30 seconds while the model loads (~257 MB). Subsequent predictions are faster.

If only `tokenizer.json` and `config.json` exist under `distilbert-best/` but not `model.safetensors`, DistilBERT will not appear in the dropdown. The classical models still work.

## Troubleshooting

| Problem | Likely cause | Fix |
|---------|--------------|-----|
| `FileNotFoundError` for `.joblib` | Model files not generated | Run [notebook 03](../notebooks/03_tfidf_sklearn_lr_svm.ipynb) or copy artifacts into `outputs/models/` |
| `ModuleNotFoundError: No module named 'streamlit'` | Virtual environment not active or deps not installed | `source .venv/bin/activate` then `pip install -r requirements.txt` |
| `ModuleNotFoundError: No module named 'preprocessing'` | Running from wrong directory | Run `streamlit run demo-app/app.py` from the **project root** |
| App loads but predictions seem wrong | Preprocessing mismatch | Do not edit `preprocessing.py` independently of [notebook 01](../notebooks/01_data_preprocessing.ipynb) |
| Port already in use | Another Streamlit instance running | Use `--server.port 8502` or stop the other process |
| DistilBERT missing from dropdown | `model.safetensors` not present | Expected without notebook 04; classical models still work |
| DistilBERT very slow | Running on CPU | Normal for first load; use GPU training environment for faster inference if needed |

## File reference

| File | Description |
|------|-------------|
| [`app.py`](app.py) | Streamlit UI, model loading, and inference logic |
| [`preprocessing.py`](preprocessing.py) | Text cleaning (`clean_text`, `build_full_text`) — must match training |
| [`samples.py`](samples.py) | Demo articles with known labels for presentation |

## Model performance and limitations

For full evaluation metrics, error analysis, and ethics discussion, see:

- [Project README](../README.md) — full pipeline, notebook order, and team roles
- [Final report](../docs/en/final-report.md) — test metrics, false positives/negatives, domain-shift findings

Known limitations (also shown in the app sidebar):

- Training data is US-politics-heavy; performance may drop on other outlets (e.g. BBC articles in error analysis).
- False positives can flag legitimate news as FAKE.
- The model may learn source/style patterns rather than factual falsity.

## Related notebooks

| Notebook | Purpose |
|----------|---------|
| [`01_data_preprocessing.ipynb`](../notebooks/01_data_preprocessing.ipynb) | Clean data, create train/val/test splits |
| [`03_tfidf_sklearn_lr_svm.ipynb`](../notebooks/03_tfidf_sklearn_lr_svm.ipynb) | Train and export `.joblib` models used by this demo |
| [`04_distilbert_finetuning.ipynb`](../notebooks/04_distilbert_finetuning.ipynb) | Fine-tune and export DistilBERT (optional) |

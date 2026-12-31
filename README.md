# Credit Risk ML Pipeline

[![CI](https://github.com/elikantecharan/credit-risk-ml-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/elikantecharan/credit-risk-ml-pipeline/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-orange.svg)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)

An end-to-end **credit-risk (loan default) classification pipeline** built with **scikit-learn**, **FastAPI**, **pytest**, and **GitHub Actions CI** using the public **UCI German Credit dataset** (`OpenML: credit-g`, 1,000 rows, 20 features).

---

## Key Engineering Practices

- **No Data Leakage:** Stratified train/test split happens *before* fitting any imputer, scaler, or encoder via `ColumnTransformer` + `Pipeline`.
- **Real Model Comparison:** Benchmarks 3 classifiers using **5-fold Stratified Cross-Validation** on ROC-AUC:
  1. `LogisticRegression(class_weight="balanced")` (baseline)
  2. `RandomForestClassifier(class_weight="balanced")`
  3. `HistGradientBoostingClassifier`
- **Honest Evaluation & Explainability:** Outputs held-out `ROC-AUC`, `Precision`, `Recall`, `F1`, `Accuracy`, plus ROC curve, confusion matrix, and permutation feature importance plots under `reports/`.
- **Serving API Without Fake Fallbacks:** FastAPI service (`app/main.py`) validates requests with Pydantic and returns HTTP `503` if no trained model artifact exists.
- **Automated Tests & CI:** Offline-safe `pytest` suite covering preprocessing, training, artifact generation, and FastAPI endpoints on every push.

---

## Project Structure

```text
credit-risk-ml-pipeline/
├── .github/workflows/ci.yml    # GitHub Actions pytest CI
├── app/
│   └── main.py                 # FastAPI service (/health, /predict)
├── notebooks/
│   └── train_colab.ipynb       # 1-click Google Colab training notebook
├── src/
│   ├── data.py                 # OpenML credit-g & local CSV loader
│   ├── preprocess.py           # Leak-free ColumnTransformer builder
│   └── train.py                # CV model comparison, artifact & plot exporter
├── tests/
│   └── test_pipeline.py        # Preprocessing, training, and API unit tests
├── requirements.txt
└── README.md
```

---

## Quick Start

### Option A — Run in Google Colab (Zero Local Setup)
Open `notebooks/train_colab.ipynb` in [Google Colab](https://colab.research.google.com/) and run all cells to download the real dataset, train all 3 models, inspect real metrics, and view ROC / confusion-matrix / feature-importance charts.

### Option B — Run Locally
```bash
git clone https://github.com/elikantecharan/credit-risk-ml-pipeline.git
cd credit-risk-ml-pipeline
pip install -r requirements.txt

# Train & compare models (downloads OpenML credit-g automatically)
python -m src.train

# Start the FastAPI server
uvicorn app.main:app --reload

# Run tests
python -m pytest -v
```

---

## Metrics & Plots

No placeholder numbers are committed here. After running `python -m src.train` (locally or in Colab), paste your real results table from `reports/metrics.json` and commit the generated plots (`reports/roc_curve.png`, `reports/confusion_matrix.png`, `reports/feature_importance.png`).

---

## Author

**Elikante Charan**
- GitHub: [@elikantecharan](https://github.com/elikantecharan)
- Email: [elikantecharan@gmail.com](mailto:elikantecharan@gmail.com)
- Portfolio: [https://elikantecharan.github.io/portfolio/](https://elikantecharan.github.io/portfolio/)

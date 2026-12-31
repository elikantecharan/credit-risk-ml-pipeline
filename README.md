# Credit Risk ML Pipeline

[![Live Demo](https://img.shields.io/badge/Live_Demo-Render-46E3B7.svg)](https://credit-risk-predictor-44lp.onrender.com/)
[![CI](https://github.com/elikantecharan/credit-risk-ml-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/elikantecharan/credit-risk-ml-pipeline/actions/workflows/ci.yml)
[![Train & Evaluate Model](https://github.com/elikantecharan/credit-risk-ml-pipeline/actions/workflows/train.yml/badge.svg)](https://github.com/elikantecharan/credit-risk-ml-pipeline/actions/workflows/train.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-orange.svg)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)

An end-to-end **credit-risk (loan default) classification pipeline** built with **scikit-learn**, **FastAPI**, **pytest**, and **GitHub Actions CI/CD** using the public **UCI German Credit dataset** (`OpenML: credit-g`, **1,000 rows, 20 features**, 30.0% bad-credit rate).

- **Live Web App:** [https://credit-risk-predictor-44lp.onrender.com/](https://credit-risk-predictor-44lp.onrender.com/)
- **API Docs (Swagger UI):** [https://credit-risk-predictor-44lp.onrender.com/docs](https://credit-risk-predictor-44lp.onrender.com/docs)

![Live Credit Risk Predictor Web App](docs/screenshot.png)

---

## Real Results (800 Train / 200 Test Stratified Split)

Generated automatically by GitHub Actions ([training run 53005161077](https://github.com/elikantecharan/credit-risk-ml-pipeline/actions/runs/53005161077)) and stored in [`reports/metrics.json`](reports/metrics.json):

| Model | 5-Fold CV ROC-AUC | Test ROC-AUC | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| **`random_forest`** *(selected by CV)* | **0.787 ± 0.036** | 0.802 | 0.586 | 0.567 | 0.576 | 0.750 |
| `logistic_regression` | 0.769 ± 0.053 | **0.806** | 0.558 | **0.800** | **0.658** | 0.750 |
| `hist_gradient_boosting` | 0.780 ± 0.039 | 0.768 | **0.617** | 0.483 | 0.542 | **0.755** |

**Key takeaway:** All three models hit ~75% accuracy, showing why accuracy alone hides business tradeoffs. `random_forest` had the strongest and most stable 5-fold CV ROC-AUC (`0.787 ± 0.036`), while class-weighted `logistic_regression` caught **80% of bad-credit cases** (`Recall: 0.800`, `F1: 0.658`).

### Evaluation Plots

| ROC Curve Comparison | Confusion Matrix (`random_forest`) |
|---|---|
| ![ROC Curve Comparison](reports/roc_curve.png) | ![Confusion Matrix](reports/confusion_matrix.png) |

![Permutation Feature Importance](reports/feature_importance.png)

---

## Key Engineering Practices

- **No Data Leakage:** Stratified train/test split happens *before* fitting any imputer, scaler, or encoder via `ColumnTransformer` + `Pipeline`.
- **Reproducible Training Workflow:** `.github/workflows/train.yml` fetches the dataset, trains all 3 models, uploads `credit_risk_model.joblib` as an artifact, and commits `reports/`.
- **Serving API Without Fake Fallbacks:** FastAPI service (`app/main.py`) validates requests with Pydantic and returns HTTP `503` if no trained model artifact exists.
- **Automated Tests & CI:** Offline-safe `pytest` suite covering preprocessing, training, artifact generation, and FastAPI endpoints on every push.

---

## Project Structure

```text
credit-risk-ml-pipeline/
├── .github/workflows/
│   ├── ci.yml                  # Automated pytest CI on every push
│   └── train.yml               # On-demand training + artifact + report export
├── app/
│   └── main.py                 # FastAPI service (/health, /predict)
├── notebooks/
│   └── train_colab.ipynb       # 1-click Google Colab training notebook
├── reports/
│   ├── metrics.json            # Real CV and test metrics
│   ├── roc_curve.png           # ROC curve comparing all 3 models
│   ├── confusion_matrix.png    # Confusion matrix for winning model
│   └── feature_importance.png  # Permutation importance (ROC-AUC)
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

## How to Run

### Option 1 — Run on GitHub Actions (No Setup)
1. Open the **Actions** tab on GitHub → select **Train & Evaluate Model**.
2. Click **Run workflow** → **Run workflow**.
3. Download the trained `credit-risk-model` artifact from the completed run.

### Option 2 — Run in Google Colab (Free, No Local Python Needed)
1. Open [`notebooks/train_colab.ipynb` in Google Colab](https://colab.research.google.com/github/elikantecharan/credit-risk-ml-pipeline/blob/main/notebooks/train_colab.ipynb).
2. Click **Runtime → Run all**.

### Option 3 — Run Locally (Windows / Mac / Linux)
```bash
git clone https://github.com/elikantecharan/credit-risk-ml-pipeline.git
cd credit-risk-ml-pipeline
pip install -r requirements.txt

# 1. Train models and generate reports/metrics.json + plots
python -m src.train

# 2. Run automated tests
python -m pytest -v

# 3. Start the FastAPI server
uvicorn app.main:app --reload
# Open http://127.0.0.1:8000/docs to test /health and /predict interactively
```

---

## Author

**Elikante Charan**
- GitHub: [@elikantecharan](https://github.com/elikantecharan)
- Email: [elikantecharan@gmail.com](mailto:elikantecharan@gmail.com)
- Portfolio: [https://elikantecharan.github.io/portfolio/](https://elikantecharan.github.io/portfolio/)

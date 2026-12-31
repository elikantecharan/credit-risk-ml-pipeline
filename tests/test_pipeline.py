import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app import main as api_main
from src.preprocess import build_preprocessor
from src.train import train_and_compare


def _make_synthetic_dataset(n: int = 120, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "duration": rng.integers(6, 60, size=n),
            "credit_amount": rng.integers(500, 15000, size=n).astype(float),
            "age": rng.integers(20, 70, size=n),
            "checking_status": rng.choice(["<0", "0<=X<200", "no checking"], size=n),
            "purpose": rng.choice(["car", "education", "business"], size=n),
        }
    )
    # Introduce a missing value to verify imputation
    X.loc[0, "credit_amount"] = np.nan
    score = (X["credit_amount"].fillna(4000) / 15000.0) + (X["duration"] / 60.0)
    y = pd.Series((score > score.quantile(0.65)).astype(int), name="target")
    return X, y


def test_preprocessor_handles_missing_and_unseen_categories():
    X, _ = _make_synthetic_dataset(40)
    prep = build_preprocessor(X)
    transformed = prep.fit_transform(X)
    assert not np.isnan(transformed).any()

    unseen = X.iloc[[0]].copy()
    unseen["checking_status"] = "brand_new_category"
    transformed_unseen = prep.transform(unseen)
    assert transformed_unseen.shape[1] == transformed.shape[1]


def test_train_and_compare_creates_artifacts_and_valid_metrics(tmp_path):
    X, y = _make_synthetic_dataset(120)
    model_path = tmp_path / "model.joblib"
    reports_dir = tmp_path / "reports"

    best_name, summary = train_and_compare(
        X,
        y,
        model_path=str(model_path),
        reports_dir=str(reports_dir),
        cv_splits=3,
        generate_plots=True,
    )

    assert best_name in summary["models"]
    assert model_path.exists()
    assert (reports_dir / "metrics.json").exists()
    assert (reports_dir / "roc_curve.png").exists()
    assert (reports_dir / "confusion_matrix.png").exists()
    assert (reports_dir / "feature_importance.png").exists()
    for info in summary["models"].values():
        assert 0.0 <= info["test_metrics"]["roc_auc"] <= 1.0


def test_api_returns_503_when_model_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(api_main, "MODEL_PATH", str(tmp_path / "missing.joblib"))
    client = TestClient(api_main.app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is False

    resp = client.post("/predict", json={"features": {"duration": 12}})
    assert resp.status_code == 503


def test_api_predicts_valid_probability_and_risk_tier(monkeypatch, tmp_path):
    X, y = _make_synthetic_dataset(120)
    model_path = tmp_path / "model.joblib"
    train_and_compare(
        X,
        y,
        model_path=str(model_path),
        reports_dir=str(tmp_path / "reports"),
        cv_splits=3,
        generate_plots=False,
    )

    monkeypatch.setattr(api_main, "MODEL_PATH", str(model_path))
    client = TestClient(api_main.app)
    sample = X.iloc[1].to_dict()
    resp = client.post("/predict", json={"features": sample})

    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["default_probability"] <= 1.0
    assert body["prediction"] in (0, 1)
    assert body["risk_tier"] in ("Low", "Medium", "High")

"""Dataset loading helpers for the Credit Risk ML pipeline."""

from typing import Optional, Tuple

import pandas as pd
from sklearn.datasets import fetch_openml

TARGET_COL = "target"


def load_german_credit(csv_path: Optional[str] = None) -> Tuple[pd.DataFrame, pd.Series]:
    """Load the UCI German Credit dataset (OpenML credit-g, 1,000 rows, 20 features).

    Binary target:
        1 -> bad credit (default / high risk)
        0 -> good credit (low risk)

    If ``csv_path`` is provided, loads from a local CSV containing a ``target`` column
    (or ``class`` column with ``'good'`` / ``'bad'`` values).
    """
    if csv_path:
        df = pd.read_csv(csv_path)
        if TARGET_COL in df.columns:
            y = df[TARGET_COL].astype(int)
            X = df.drop(columns=[TARGET_COL])
        elif "class" in df.columns:
            y = (df["class"].astype(str).str.lower() == "bad").astype(int)
            X = df.drop(columns=["class"])
        else:
            raise ValueError("CSV must contain either a 'target' or 'class' column.")
        return X, y

    dataset = fetch_openml(name="credit-g", version=1, as_frame=True)
    X = dataset.data.copy()
    y = (dataset.target.astype(str).str.lower() == "bad").astype(int)
    y.name = TARGET_COL
    return X, y

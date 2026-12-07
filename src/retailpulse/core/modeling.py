"""Training and evaluating the churn model (stage 1: Logistic Regression only)."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def make_logistic_regression(random_state: int) -> Pipeline:
    """log1p (RFM values are very skewed) -> standard scaling -> Logistic Regression."""
    return Pipeline([
        ("log1p", FunctionTransformer(np.log1p)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, random_state=random_state)),
    ])


def train_and_evaluate(
    features: pd.DataFrame,
    feature_columns: list[str],
    label_column: str,
    random_state: int,
    test_size: float,
) -> tuple[Pipeline, dict]:
    """Split, train, and compute test-set metrics. Returns (fitted model, metrics)."""
    X = features[feature_columns]
    y = features[label_column]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    model = make_logistic_regression(random_state)
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()

    metrics = {
        "model": "LogisticRegression",
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "f1": round(float(f1_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, pred)), 4),
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "churn_rate_train": round(float(y_train.mean()), 4),
        "churn_rate_test": round(float(y_test.mean()), 4),
        "threshold": 0.5,
        "feature_columns": feature_columns,
        "random_state": random_state,
    }
    return model, metrics


def save_model(model: Pipeline, path: Path, metadata: dict) -> None:
    """Save the model together with what is needed to use it correctly later."""
    joblib.dump({"model": model, **metadata}, path)

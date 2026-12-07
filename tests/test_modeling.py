import numpy as np
import pandas as pd

from retailpulse import config
from retailpulse.core.modeling import train_and_evaluate


def _features(n=400):
    """Synthetic customers where churn depends on recency, so a model can learn it."""
    rng = np.random.default_rng(0)
    recency = rng.integers(0, 300, n)
    return pd.DataFrame({
        "recency_days": recency,
        "frequency": rng.integers(1, 20, n),
        "monetary": rng.uniform(10, 5000, n),
        "tenure_days": recency + rng.integers(0, 300, n),
        "avg_order_value": rng.uniform(10, 500, n),
        "churn": (recency + rng.normal(0, 60, n) > 150).astype(int),
    })


def _train(df):
    return train_and_evaluate(df, config.FEATURE_COLUMNS, "churn", random_state=42, test_size=0.2)


def test_learns_signal_and_reports_metrics():
    _, m = _train(_features())
    assert m["roc_auc"] > 0.8
    for key in ("f1", "precision", "recall", "accuracy"):
        assert 0 <= m[key] <= 1
    assert m["n_test"] == 80 and m["n_train"] == 320


def test_reproducible():
    df = _features()
    assert _train(df)[1] == _train(df)[1]

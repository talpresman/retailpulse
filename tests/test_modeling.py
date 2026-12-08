import numpy as np
import pandas as pd

from retailpulse import config
from retailpulse.core.modeling import compare_models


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


def _compare(df, tie_margin=0.0):
    return compare_models(df, config.FEATURE_COLUMNS, "churn", config.MODEL_NAMES,
                          random_state=42, test_size=0.2, cv_folds=5, tie_margin=tie_margin)


def test_both_models_trained_and_reported():
    model, r = _compare(_features())
    assert set(r["models"]) == {"LogisticRegression", "RandomForest"}
    for m in r["models"].values():
        assert m["test"]["roc_auc"] > 0.8 and m["cv_roc_auc_mean"] > 0.8
        assert 0 <= m["test"]["precision"] <= 1 and 0 <= m["test"]["recall"] <= 1
        assert list(m["feature_importance"])[0] == "recency_days"  # the true signal ranks first
    assert r["n_test"] == 80 and r["n_train"] == 320
    assert hasattr(model, "predict_proba")


def test_best_is_chosen_by_cv_not_test():
    _, r = _compare(_features(), tie_margin=0.0)  # no ties: the pure CV winner
    best_by_cv = max(r["models"], key=lambda n: r["models"][n]["cv_roc_auc_mean"])
    assert r["best_model"] == best_by_cv


def test_tie_goes_to_the_simpler_model():
    # With a huge margin every model ties, so the first (simplest) one must win
    _, r = _compare(_features(), tie_margin=1.0)
    assert r["best_model"] == "LogisticRegression"
    assert "tie" in r["selection_note"] or r["selection_note"].startswith("LogisticRegression has")


def test_reproducible():
    df = _features()
    assert _compare(df)[1] == _compare(df)[1]

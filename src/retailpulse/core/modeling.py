"""Training and comparing the churn models: Logistic Regression vs Random Forest.

How the winner is chosen, without peeking at the test set:
1. Split once: 80% train, 20% test (stratified, random_state fixed).
2. On the TRAIN part only, run 5-fold cross-validation for each model.
3. The model with the highest mean CV ROC-AUC wins, UNLESS a simpler model is within
   `tie_margin` of it. Then it is a tie and the simpler model wins (easier to explain,
   less risk of overfitting). `model_names` must be ordered from simplest to most complex.
4. Every model is then fitted on the full train part and scored ONCE on the test part.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def make_model(name: str, random_state: int):
    if name == "LogisticRegression":
        # log1p because RFM values are very skewed, then scaling, which LR needs
        return Pipeline([
            ("log1p", FunctionTransformer(np.log1p)),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=random_state)),
        ])
    if name == "RandomForest":
        # Trees don't care about scale. min_samples_leaf=5 stops them memorising single customers.
        return RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=random_state
        )
    raise ValueError(f"unknown model: {name}")


def _importance(model, name: str, feature_columns: list[str]) -> dict:
    """RF: impurity importance. LR: absolute coefficient on the scaled features."""
    if name == "RandomForest":
        values = model.feature_importances_
    else:
        values = np.abs(model.named_steps["model"].coef_[0])
    return {c: round(float(v), 4) for c, v in sorted(zip(feature_columns, values), key=lambda x: -x[1])}


def _test_metrics(model, X_test, y_test) -> dict:
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "f1": round(float(f1_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, pred)), 4),
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def split(features: pd.DataFrame, feature_columns: list[str], label_column: str,
          random_state: int, test_size: float):
    """The one train/test split used everywhere (training, and the app to know who was unseen)."""
    return train_test_split(
        features[feature_columns], features[label_column],
        test_size=test_size, stratify=features[label_column], random_state=random_state,
    )


def compare_models(
    features: pd.DataFrame,
    feature_columns: list[str],
    label_column: str,
    model_names: list[str],
    random_state: int,
    test_size: float,
    cv_folds: int,
    tie_margin: float,
):
    """Train every model and pick one (see the module docstring). Returns (model, results)."""
    X_train, X_test, y_train, y_test = split(
        features, feature_columns, label_column, random_state, test_size
    )
    cv =StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    fitted, models = {}, {}
    for name in model_names:
        cv_scores = cross_val_score(make_model(name, random_state), X_train, y_train,
                                    cv=cv, scoring="roc_auc")
        model = make_model(name, random_state).fit(X_train, y_train)
        fitted[name] = model
        models[name] = {
            "cv_roc_auc_mean": round(float(cv_scores.mean()), 4),
            "cv_roc_auc_std": round(float(cv_scores.std()), 4),
            "test": _test_metrics(model, X_test, y_test),
            "feature_importance": _importance(model, name, feature_columns),
        }

    top = max(model_names, key=lambda n: models[n]["cv_roc_auc_mean"])
    top_score = models[top]["cv_roc_auc_mean"]
    # First model in the (simplest-first) list that is within the margin of the top score
    best = next(n for n in model_names
                if n == top or top_score - models[n]["cv_roc_auc_mean"] < tie_margin)
    if best == top:
        note = f"{best} has the highest CV ROC-AUC."
    else:
        note = (f"{top} has the highest CV ROC-AUC, but {best} is within {tie_margin} of it "
                f"({top_score - models[best]['cv_roc_auc_mean']:.4f} lower), so it is a tie and "
                f"the simpler model, {best}, is selected.")
    results = {
        "best_model": best,
        "selection_rule": (f"highest mean ROC-AUC in {cv_folds}-fold CV on the training set; "
                           f"a difference below {tie_margin} is a tie, won by the simpler model"),
        "selection_note": note,
        "tie_margin": tie_margin,
        "models": models,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "churn_rate_train": round(float(y_train.mean()), 4),
        "churn_rate_test": round(float(y_test.mean()), 4),
        "threshold": 0.5,
        "cv_folds": cv_folds,
        "feature_columns": feature_columns,
        "random_state": random_state,
    }
    return fitted[best], results


def save_model(model, path: Path, metadata: dict) -> None:
    """Save the model together with what is needed to use it correctly later."""
    joblib.dump({"model": model, **metadata}, path)

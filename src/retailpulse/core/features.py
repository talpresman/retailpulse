"""Customer-level RFM features and the churn label, built around a cutoff date.

Leakage rule: features see only transactions BEFORE the cutoff.
The label looks only at the window [cutoff, cutoff + window_days).
"""
import numpy as np
import pandas as pd


def build_features(
    df: pd.DataFrame,
    cutoff_date: str,
    window_days: int,
    lookback_days: int,
    id_column: str = "customer_id",
) -> pd.DataFrame:
    """One row per ACTIVE customer, with RFM features and `churn`.

    Active = at least one purchase in the `lookback_days` before the cutoff.
    The features still use the customer's whole history before the cutoff.
    """
    cutoff = pd.Timestamp(cutoff_date)
    active_from = cutoff - pd.Timedelta(days=lookback_days)
    window_end = cutoff + pd.Timedelta(days=window_days)
    data_end = df["InvoiceDate"].max().normalize()
    if window_end > data_end:
        raise ValueError(
            f"cutoff {cutoff.date()} + {window_days} days ends after the data ({data_end.date()})"
        )

    before = df[df["InvoiceDate"] < cutoff]
    in_window = df[(df["InvoiceDate"] >= cutoff) & (df["InvoiceDate"] < window_end)]

    g = before.groupby("Customer ID")
    last_purchase = g["InvoiceDate"].max()
    first_purchase = g["InvoiceDate"].min()

    feats = pd.DataFrame({
        "recency_days": (cutoff - last_purchase).dt.days,
        "frequency": g["Invoice"].nunique(),
        "monetary": g["TotalPrice"].sum(),
        "tenure_days": (cutoff - first_purchase).dt.days,
    })
    feats["avg_order_value"] = feats["monetary"] / feats["frequency"]

    # Population: drop customers whose last purchase was before the lookback window
    feats = feats[last_purchase >= active_from]

    bought_in_window = feats.index.isin(in_window["Customer ID"].unique())
    feats["churn"] = (~bought_in_window).astype(int)

    feats.index.name = id_column
    return feats.reset_index().sort_values(id_column).reset_index(drop=True)


def check_features(df: pd.DataFrame, feature_columns: list[str], label_column: str) -> list[str]:
    """Check features.csv before training. Returns a list of problems (empty = OK)."""
    missing = [c for c in feature_columns + [label_column] if c not in df.columns]
    if missing:
        return [f"features are missing columns: {missing}"]

    errors = []
    if len(df) == 0:
        return ["features table is empty"]

    numeric = df[feature_columns]
    non_numeric = [c for c in feature_columns if not pd.api.types.is_numeric_dtype(numeric[c])]
    if non_numeric:
        return [f"feature columns are not numeric: {non_numeric}"]

    nulls = numeric.isna().sum()
    for col, n in nulls[nulls > 0].items():
        errors.append(f"feature '{col}' has {int(n)} missing values")
    if np.isinf(numeric.to_numpy(dtype=float)).any():
        errors.append("features contain infinite values")
    if (numeric < 0).any().any():
        errors.append("features contain negative values (RFM values must be >= 0)")

    labels = set(df[label_column].dropna().unique())
    if not labels <= {0, 1}:
        errors.append(f"label '{label_column}' must be 0/1, found {sorted(labels)}")
    elif len(labels) < 2:
        errors.append(f"label '{label_column}' has only one class: {labels}")
    return errors

"""Churn prediction for one customer, used by the Streamlit app."""
import pandas as pd


def customer_status(
    customer_id: int, features: pd.DataFrame, purchases: pd.DataFrame,
    cutoff_date: str, lookback_days: int, id_column: str = "customer_id",
) -> dict:
    """Is this customer in the model's population? If not, explain why.

    `purchases` needs the columns "Customer ID" and "InvoiceDate" from the clean data.
    Returns {"status": ..., "message": ...}; status is one of
    in_population / unknown / no_purchase_before_cutoff / inactive.
    """
    if customer_id in set(features[id_column]):
        return {"status": "in_population", "message": ""}

    cutoff = pd.Timestamp(cutoff_date)
    dates = purchases.loc[purchases["Customer ID"] == customer_id, "InvoiceDate"]
    if dates.empty:
        return {"status": "unknown", "message": f"Customer {customer_id} does not appear in the clean data."}

    before = dates[dates < cutoff]
    if before.empty:
        return {"status": "no_purchase_before_cutoff",
                "message": f"Customer {customer_id} first bought on {dates.min():%Y-%m-%d}, after the cutoff "
                           f"({cutoff:%Y-%m-%d}), so there is no history to predict from."}
    return {"status": "inactive",
            "message": f"Customer {customer_id} last bought on {before.max():%Y-%m-%d}, more than "
                       f"{lookback_days} days before the cutoff. They had already left, so they are "
                       f"not part of the population the model predicts for."}


def predict_proba(model, row: pd.Series, feature_columns: list[str]) -> float:
    """Churn probability for one customer's feature row."""
    # astype(float): a single row comes out as dtype object, and np.log1p can't handle that
    x = row[feature_columns].astype(float).to_frame().T
    return float(model.predict_proba(x)[0, 1])

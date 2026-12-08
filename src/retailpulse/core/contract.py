"""The dataset contract: what clean data must look like, and the check against it.

The JSON structure is fixed (see REQUIRED_KEYS) so the Flow can always parse it.
The rules (Quantity > 0, no cancelled invoices, ...) are written here in code,
not learned from the data, so a bug in cleaning is caught by the check.
"""
import pandas as pd
from pandas.api import types as ptypes

CONTRACT_VERSION = "1.0"
REQUIRED_KEYS = [
    "version", "dataset", "schema", "constraints",
    "allowed_values", "assumptions", "churn_definition",
]

SCHEMA = {
    "Invoice": {"dtype": "string", "nullable": False},
    "StockCode": {"dtype": "string", "nullable": False},
    "Description": {"dtype": "string", "nullable": True},
    "Quantity": {"dtype": "integer", "nullable": False},
    "InvoiceDate": {"dtype": "datetime", "nullable": False},
    "Price": {"dtype": "float", "nullable": False},
    "Customer ID": {"dtype": "integer", "nullable": False},
    "Country": {"dtype": "string", "nullable": False},
    "TotalPrice": {"dtype": "float", "nullable": False},
}

CONSTRAINTS = {
    "Quantity": {"min_exclusive": 0},
    "Price": {"min_exclusive": 0},
    "Invoice": {"must_not_start_with": "C"},
    "TotalPrice": {"equals": "Quantity * Price"},
    "rows": {"no_exact_duplicates": True},
}

ASSUMPTIONS = [
    "Each row is one product line inside an invoice.",
    "Rows without a Customer ID cannot be linked to a customer and are dropped.",
    "Invoices starting with 'C' are cancellations and are dropped.",
    "Rows with Quantity <= 0 or Price <= 0 are returns, adjustments or errors and are dropped.",
    "Many customers are wholesalers, so order sizes vary a lot.",
    "December 2011 is a partial month (data ends on 2011-12-09).",
]

_DTYPE_CHECKS = {
    "string": lambda s: ptypes.is_string_dtype(s) or ptypes.is_object_dtype(s),
    "integer": ptypes.is_integer_dtype,
    "float": ptypes.is_numeric_dtype,
    "datetime": ptypes.is_datetime64_any_dtype,
}


def build_contract(
    df: pd.DataFrame, cutoff_date: str, window_days: int, lookback_days: int
) -> dict:
    """Build the contract dict from the fixed rules plus facts about the clean data."""
    cutoff = pd.Timestamp(cutoff_date)
    window_end = cutoff + pd.Timedelta(days=window_days)
    active_from = cutoff - pd.Timedelta(days=lookback_days)
    data_end = df["InvoiceDate"].max()
    return {
        "version": CONTRACT_VERSION,
        "dataset": {
            "name": "Online Retail II (UCI 502)",
            "grain": "one row per product line in an invoice",
            "rows": int(len(df)),
            "customers": int(df["Customer ID"].nunique()),
            "date_min": str(df["InvoiceDate"].min()),
            "date_max": str(data_end),
        },
        "schema": SCHEMA,
        "constraints": CONSTRAINTS,
        "allowed_values": {"Country": sorted(df["Country"].dropna().unique().tolist())},
        "assumptions": ASSUMPTIONS,
        "churn_definition": {
            "cutoff_date": cutoff.strftime("%Y-%m-%d"),
            "window_days": int(window_days),
            "window_end": window_end.strftime("%Y-%m-%d"),
            "data_end": data_end.strftime("%Y-%m-%d"),
            "active_lookback_days": int(lookback_days),
            "active_from": active_from.strftime("%Y-%m-%d"),
            "population": (
                "customers with at least one purchase with "
                "active_from <= InvoiceDate < cutoff_date"
            ),
            "features_rule": "RFM features use only transactions with InvoiceDate < cutoff_date",
            "label_rule": (
                "churn = 1 if the customer has no purchase with "
                "cutoff_date <= InvoiceDate < window_end, otherwise 0"
            ),
            "cutoff_rule": "cutoff_date + window_days must not be after data_end",
        },
    }


def validate_contract(contract: dict) -> list[str]:
    """Check the contract file itself: fixed keys present and a legal cutoff."""
    errors = [f"contract is missing key '{k}'" for k in REQUIRED_KEYS if k not in contract]
    if errors:
        return errors

    churn = contract["churn_definition"]
    try:
        cutoff = pd.Timestamp(churn["cutoff_date"])
        data_end = pd.Timestamp(churn["data_end"])
        window = int(churn["window_days"])
        lookback = int(churn["active_lookback_days"])
    except (KeyError, ValueError, TypeError) as e:
        return [f"churn_definition is incomplete or invalid: {e}"]

    if lookback <= 0:
        errors.append(f"active_lookback_days is {lookback}, must be positive")
    if window < 90:
        errors.append(f"churn window is {window} days, must be at least 90")
    if cutoff + pd.Timedelta(days=window) > data_end:
        errors.append(
            f"cutoff {cutoff.date()} is less than {window} days before the end of data ({data_end.date()})"
        )
    return errors


def validate_data(df: pd.DataFrame, contract: dict) -> list[str]:
    """Check clean data against the contract. Returns a list of problems (empty = OK)."""
    errors = []
    schema = contract["schema"]

    missing = [c for c in schema if c not in df.columns]
    if missing:
        return [f"clean data is missing columns: {missing}"]

    for col, rule in schema.items():
        if not _DTYPE_CHECKS[rule["dtype"]](df[col]):
            errors.append(f"column '{col}' should be {rule['dtype']}, got {df[col].dtype}")
        if not rule["nullable"] and df[col].isna().any():
            errors.append(f"column '{col}' has {int(df[col].isna().sum())} missing values")

    if (df["Quantity"] <= 0).any():
        errors.append(f"{int((df['Quantity'] <= 0).sum())} rows have Quantity <= 0")
    if (df["Price"] <= 0).any():
        errors.append(f"{int((df['Price'] <= 0).sum())} rows have Price <= 0")
    cancelled = df["Invoice"].astype(str).str.startswith("C")
    if cancelled.any():
        errors.append(f"{int(cancelled.sum())} rows are cancelled invoices (start with C)")
    if df.duplicated().any():
        errors.append(f"{int(df.duplicated().sum())} exact duplicate rows")
    wrong_total = (df["TotalPrice"] - df["Quantity"] * df["Price"]).abs() > 1e-6
    if wrong_total.any():
        errors.append(f"{int(wrong_total.sum())} rows where TotalPrice != Quantity * Price")

    allowed = set(contract["allowed_values"]["Country"])
    unknown = set(df["Country"].dropna().unique()) - allowed
    if unknown:
        errors.append(f"unknown Country values: {sorted(unknown)[:5]}")
    return errors

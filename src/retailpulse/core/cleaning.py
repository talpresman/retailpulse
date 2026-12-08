"""Loading and cleaning the raw Online Retail II data."""
from pathlib import Path

import pandas as pd

RAW_COLUMNS = [
    "Invoice", "StockCode", "Description", "Quantity",
    "InvoiceDate", "Price", "Customer ID", "Country",
]


def load_raw(xlsx_path: Path, cache_path: Path | None = None) -> pd.DataFrame:
    """Read both Excel sheets (one per year) and stack them into one table.

    Reading the 45MB Excel file takes about a minute, so the combined table is
    saved once as parquet and reused on later runs.
    """
    if cache_path is not None and Path(cache_path).exists():
        return pd.read_parquet(cache_path)

    # A few Description cells are numbers, so text columns are read as str explicitly.
    sheets = pd.read_excel(
        xlsx_path, sheet_name=None,
        dtype={"Invoice": str, "StockCode": str, "Description": str, "Country": str},
    )
    df = pd.concat(sheets.values(), ignore_index=True)

    if cache_path is not None:
        df.to_parquet(cache_path, index=False)
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply the cleaning rules in order and count the rows each one removes.

    Returns the clean table and a summary dict that is saved as JSON.
    """
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Raw data is missing columns: {missing}")

    steps = []

    def apply(name: str, mask_keep: pd.Series) -> None:
        nonlocal df
        before = len(df)
        df = df[mask_keep]
        steps.append({"step": name, "rows_removed": before - len(df), "rows_left": len(df)})

    rows_in = len(df)
    df = df.copy()
    df["Invoice"] = df["Invoice"].astype(str)

    apply("missing Customer ID", df["Customer ID"].notna())
    apply("cancelled invoice (starts with C)", ~df["Invoice"].str.startswith("C"))
    apply("Quantity <= 0", df["Quantity"] > 0)
    apply("Price <= 0", df["Price"] > 0)
    apply("exact duplicate row", ~df.duplicated(keep="first"))

    # Types and the derived column
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["Customer ID"] = df["Customer ID"].astype("int64")
    df["StockCode"] = df["StockCode"].astype(str)
    df["TotalPrice"] = df["Quantity"] * df["Price"]
    df = df.reset_index(drop=True)

    summary = {
        "rows_in": rows_in,
        "rows_out": len(df),
        "rows_removed_total": rows_in - len(df),
        "steps": steps,
        "customers": int(df["Customer ID"].nunique()),
        "invoices": int(df["Invoice"].nunique()),
        "date_min": str(df["InvoiceDate"].min()),
        "date_max": str(df["InvoiceDate"].max()),
    }
    return df, summary


def load_clean(path: Path) -> pd.DataFrame:
    """Read clean_data.csv back with the right types."""
    return pd.read_csv(
        path,
        dtype={"Invoice": str, "StockCode": str, "Description": str, "Country": str},
        parse_dates=["InvoiceDate"],
    )

"""Shared test data: a tiny hand-made raw table whose correct answers are known.

Cutoff 2011-09-09, 90-day window until 2011-12-08, data ends 2011-12-09.
Population: active in the 365 days before the cutoff (from 2010-09-09).
  customer 1: buys before the cutoff and again inside the window -> churn 0
  customer 2: buys before the cutoff only                        -> churn 1
  customer 3: buys only after the cutoff                         -> not in the population
  customer 4: buys before the cutoff and only after the window   -> churn 1
  customer 5: last bought more than 365 days before the cutoff   -> not in the population
Plus exactly one row for each cleaning rule.
"""
import logging
import os

import numpy as np
import pandas as pd
import pytest

from retailpulse import config

os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

CUTOFF = "2011-09-09"
WINDOW = 90
LOOKBACK = 365


def row(invoice, customer, date, qty=2, price=1.5, code="85123A", country="United Kingdom"):
    return {
        "Invoice": invoice, "StockCode": code, "Description": f"ITEM {code}",
        "Quantity": qty, "InvoiceDate": pd.Timestamp(date), "Price": price,
        "Customer ID": customer, "Country": country,
    }


def small_raw_rows() -> list[dict]:
    good = [
        row("1001", 1.0, "2011-03-01 10:00"),
        row("1002", 1.0, "2011-06-01 10:00", qty=4),
        row("1003", 1.0, "2011-10-01 10:00"),            # customer 1 inside the window
        row("1004", 2.0, "2011-02-01 10:00", price=10.0),
        row("1005", 3.0, "2011-10-05 10:00", country="France"),
        row("1006", 4.0, "2011-08-01 10:00"),
        row("1007", 4.0, "2011-12-09 12:00"),            # after the window, last day of data
        row("1012", 5.0, "2010-06-01 10:00"),            # long gone: outside the 365 days
    ]
    dirty = [
        row("1008", np.nan, "2011-05-01 10:00"),         # missing Customer ID
        row("C1009", 1.0, "2011-05-02 10:00", qty=-2),   # cancelled invoice
        row("1010", 2.0, "2011-05-03 10:00", qty=0),     # Quantity <= 0
        row("1011", 2.0, "2011-05-04 10:00", price=0),   # Price <= 0
        row("1001", 1.0, "2011-03-01 10:00"),            # exact duplicate of the first row
    ]
    return good + dirty


@pytest.fixture
def small_raw() -> pd.DataFrame:
    return pd.DataFrame(small_raw_rows())


@pytest.fixture
def big_raw() -> pd.DataFrame:
    """small_raw plus 120 random customers, enough to train a model in the Flow test."""
    rng = np.random.default_rng(42)
    rows = small_raw_rows()
    invoice = 5000
    for cust in range(100, 220):
        last_day = int(rng.integers(0, 240))  # days after 2011-01-01 of the last purchase
        for _ in range(int(rng.integers(1, 6))):
            invoice += 1
            day = int(rng.integers(0, last_day + 1))
            rows.append(row(str(invoice), float(cust), pd.Timestamp("2011-01-01") + pd.Timedelta(days=day),
                            qty=int(rng.integers(1, 20)), price=float(rng.uniform(0.5, 10))))
        if rng.random() < last_day / 240:  # recent buyers come back more often
            invoice += 1
            rows.append(row(str(invoice), float(cust), "2011-10-15 10:00"))
    return pd.DataFrame(rows)


@pytest.fixture
def tmp_project(tmp_path, monkeypatch):
    """Point every path in config at a temporary folder, so tests never touch outputs/."""
    data, outputs, logs = tmp_path / "data", tmp_path / "outputs", tmp_path / "logs"
    for d in (data, outputs, logs):
        d.mkdir()
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(config, "OUTPUTS_DIR", outputs)
    monkeypatch.setattr(config, "LOGS_DIR", logs)
    monkeypatch.setattr(config, "RAW_XLSX", data / "missing.xlsx")
    monkeypatch.setattr(config, "RAW_CACHE", data / "raw_combined.parquet")
    for name in ("CLEAN_DATA", "CLEANING_SUMMARY", "EDA_REPORT", "EDA_SUMMARY", "INSIGHTS",
                 "CONTRACT", "FEATURES", "MODEL", "METRICS", "EVALUATION_REPORT", "MODEL_CARD"):
        monkeypatch.setattr(config, name, outputs / getattr(config, name).name)

    logger = logging.getLogger("retailpulse")
    yield tmp_path
    for h in list(logger.handlers):  # the Flow logs to this test's folder; detach it afterwards
        h.close()
        logger.removeHandler(h)

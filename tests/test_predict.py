import pandas as pd
import pytest

from retailpulse import config
from retailpulse.core.cleaning import clean
from retailpulse.core.features import build_features
from retailpulse.core.modeling import make_model
from retailpulse.core.predict import customer_status, predict_proba
from tests.conftest import CUTOFF, LOOKBACK, WINDOW


@pytest.fixture
def data(small_raw):
    df, _ = clean(small_raw)
    return build_features(df, CUTOFF, WINDOW, LOOKBACK), df[["Customer ID", "InvoiceDate"]]


@pytest.mark.parametrize("customer, expected", [
    (1, "in_population"),
    (3, "no_purchase_before_cutoff"),   # only bought after the cutoff
    (5, "inactive"),                     # last bought more than 365 days before it
    (999, "unknown"),
])
def test_customer_status(data, customer, expected):
    feats, purchases = data
    assert customer_status(customer, feats, purchases, CUTOFF, LOOKBACK)["status"] == expected


def test_predict_proba_is_a_probability(big_raw):
    df, _ = clean(big_raw)
    feats = build_features(df, CUTOFF, WINDOW, LOOKBACK)
    model = make_model("LogisticRegression", 42).fit(feats[config.FEATURE_COLUMNS], feats["churn"])
    row = feats.set_index("customer_id").iloc[0]  # one row comes out as dtype object
    assert 0.0 <= predict_proba(model, row, config.FEATURE_COLUMNS) <= 1.0

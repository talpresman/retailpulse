import pandas as pd
import pytest

from retailpulse import config
from retailpulse.core.cleaning import clean
from retailpulse.core.features import build_features, check_features
from tests.conftest import CUTOFF, WINDOW


@pytest.fixture
def clean_df(small_raw):
    return clean(small_raw)[0]


def test_labels_and_population(clean_df):
    feats = build_features(clean_df, CUTOFF, WINDOW).set_index("customer_id")
    assert sorted(feats.index) == [1, 2, 4]           # customer 3 only bought after the cutoff
    assert feats.loc[1, "churn"] == 0                  # came back inside the window
    assert feats.loc[2, "churn"] == 1                  # never came back
    assert feats.loc[4, "churn"] == 1                  # came back only after the window ended


def test_rfm_values(clean_df):
    feats = build_features(clean_df, CUTOFF, WINDOW).set_index("customer_id")
    c1 = feats.loc[1]
    assert c1["frequency"] == 2                        # 1001 and 1002; 1003 is after the cutoff
    assert c1["monetary"] == pytest.approx(2 * 1.5 + 4 * 1.5)
    assert c1["recency_days"] == (pd.Timestamp(CUTOFF) - pd.Timestamp("2011-06-01 10:00")).days
    assert c1["tenure_days"] == (pd.Timestamp(CUTOFF) - pd.Timestamp("2011-03-01 10:00")).days


def test_no_leakage(clean_df):
    """Changing anything after the cutoff must not change a single feature value."""
    before = build_features(clean_df, CUTOFF, WINDOW)
    changed = clean_df.copy()
    after_cutoff = changed["InvoiceDate"] >= pd.Timestamp(CUTOFF)
    changed.loc[after_cutoff, ["Quantity", "TotalPrice"]] *= 100
    after = build_features(changed, CUTOFF, WINDOW)
    pd.testing.assert_frame_equal(before[config.FEATURE_COLUMNS], after[config.FEATURE_COLUMNS])


def test_cutoff_too_close_to_end_raises(clean_df):
    with pytest.raises(ValueError, match="ends after the data"):
        build_features(clean_df, "2011-10-01", WINDOW)


def test_check_features(clean_df):
    feats = build_features(clean_df, CUTOFF, WINDOW)
    assert check_features(feats, config.FEATURE_COLUMNS, "churn") == []
    errors = check_features(feats.drop(columns=["monetary"]), config.FEATURE_COLUMNS, "churn")
    assert errors == ["features are missing columns: ['monetary']"]
    feats.loc[0, "recency_days"] = None
    assert "missing values" in check_features(feats, config.FEATURE_COLUMNS, "churn")[0]

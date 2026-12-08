from retailpulse.core.cleaning import clean
from retailpulse.core.contract import REQUIRED_KEYS, build_contract, validate_contract, validate_data
from tests.conftest import CUTOFF, LOOKBACK, WINDOW


def _clean_and_contract(small_raw):
    df, _ = clean(small_raw)
    return df, build_contract(df, CUTOFF, WINDOW, LOOKBACK)


def test_clean_data_passes(small_raw):
    df, c = _clean_and_contract(small_raw)
    assert set(REQUIRED_KEYS) <= set(c)
    churn = c["churn_definition"]
    assert churn["cutoff_date"] == CUTOFF
    assert churn["window_end"] == "2011-12-08"
    assert churn["active_lookback_days"] == 365 and churn["active_from"] == "2010-09-09"
    assert validate_contract(c) == []
    assert validate_data(df, c) == []


def test_broken_data_is_caught(small_raw):
    df, c = _clean_and_contract(small_raw)
    df.loc[0, "Quantity"] = -5
    df.loc[1, "Invoice"] = "C999"
    errors = validate_data(df, c)
    assert any("Quantity <= 0" in e for e in errors)
    assert any("cancelled" in e for e in errors)
    assert any("TotalPrice" in e for e in errors)  # TotalPrice no longer matches row 0


def test_missing_column_is_caught(small_raw):
    df, c = _clean_and_contract(small_raw)
    assert "missing columns" in validate_data(df.drop(columns=["Country"]), c)[0]


def test_cutoff_too_late_is_caught(small_raw):
    df, _ = clean(small_raw)
    c = build_contract(df, "2011-10-01", WINDOW, LOOKBACK)  # 90 days later is after the data ends
    assert any("less than 90 days" in e for e in validate_contract(c))


def test_missing_contract_key_is_caught(small_raw):
    _, c = _clean_and_contract(small_raw)
    del c["churn_definition"]
    assert validate_contract(c) == ["contract is missing key 'churn_definition'"]


def test_missing_lookback_is_caught(small_raw):
    _, c = _clean_and_contract(small_raw)
    del c["churn_definition"]["active_lookback_days"]
    assert "incomplete" in validate_contract(c)[0]

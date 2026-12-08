from retailpulse.core.cleaning import clean


def test_each_rule_removes_exactly_its_row(small_raw):
    df, summary = clean(small_raw)
    removed = {s["step"]: s["rows_removed"] for s in summary["steps"]}
    assert removed == {
        "missing Customer ID": 1,
        "cancelled invoice (starts with C)": 1,
        "Quantity <= 0": 1,
        "Price <= 0": 1,
        "exact duplicate row": 1,
    }
    assert summary["rows_in"] == 13 and summary["rows_out"] == 8 == len(df)


def test_types_and_total_price(small_raw):
    df, _ = clean(small_raw)
    assert str(df["Customer ID"].dtype) == "int64"
    assert str(df["InvoiceDate"].dtype).startswith("datetime64")
    assert (df["TotalPrice"] == df["Quantity"] * df["Price"]).all()
    assert not df["Invoice"].str.startswith("C").any()

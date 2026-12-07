from retailpulse.core.cleaning import clean
from retailpulse.core.eda import make_eda, write_html


def test_eda_report(big_raw, tmp_path):
    df, _ = clean(big_raw)
    charts, summary = make_eda(df, tmp_path)
    assert len(charts) == 5
    assert all((tmp_path / c["file"]).exists() for c in charts)
    assert summary["last_month_is_partial"] is True   # data ends on 9 December
    assert 0 < summary["revenue_share_top20pct_customers"] <= 1

    out = tmp_path / "eda_report.html"
    write_html(charts, tmp_path, out, intro="test")
    page = out.read_text(encoding="utf-8")
    assert page.count("data:image/png;base64,") == 5

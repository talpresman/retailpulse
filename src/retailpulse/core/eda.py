"""Basic EDA: four charts saved as PNG and gathered into one self-contained HTML file."""
import base64
import html
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, never open a window
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BLUE = "#257de0"
LIGHT_BLUE = "#9dc8f7"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e5e5e5"

plt.rcParams.update({
    "figure.dpi": 110,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
})


def _money(x: float) -> str:
    return f"£{x / 1e6:.1f}M" if x >= 1e6 else f"£{x / 1e3:.0f}K"


def _barh(series: pd.Series, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    s = series.iloc[::-1]  # biggest on top
    ax.barh(s.index.astype(str), s.values, color=BLUE, height=0.6)
    ax.set_title(title, loc="left")
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(lambda v, _: _money(v))
    for y, v in enumerate(s.values):
        ax.text(v, y, " " + _money(v), va="center", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def make_eda(df: pd.DataFrame, out_dir: Path) -> tuple[list[dict], dict]:
    """Create the charts. Returns (charts [{title, file, caption}], summary numbers)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    charts, summary = [], {}

    # 1. Monthly revenue (trend + seasonality). Last month is partial.
    monthly = df.set_index("InvoiceDate")["TotalPrice"].resample("MS").sum()
    last_day = df["InvoiceDate"].max()
    partial = last_day.day < last_day.days_in_month
    fig, ax = plt.subplots(figsize=(9, 4))
    full = monthly.iloc[:-1] if partial else monthly
    ax.plot(full.index, full.values, color=BLUE, linewidth=2, marker="o", markersize=4)
    if partial:
        ax.plot(monthly.index[-2:], monthly.values[-2:], color=LIGHT_BLUE, linewidth=2, linestyle="--")
        ax.plot(monthly.index[-1], monthly.values[-1], "o", color=LIGHT_BLUE, markersize=6)
        ax.annotate(f"partial month\n(to {last_day:%d %b})", (monthly.index[-1], monthly.values[-1]),
                    textcoords="offset points", xytext=(-70, 10), fontsize=8, color=MUTED)
    ax.set_title("Monthly revenue", loc="left")
    ax.yaxis.set_major_formatter(lambda v, _: _money(v))
    fig.tight_layout()
    fig.savefig(out_dir / "monthly_revenue.png")
    plt.close(fig)
    best = full.idxmax()
    charts.append({
        "title": "Monthly revenue", "file": "monthly_revenue.png",
        "caption": f"Peak month: {best:%b %Y} ({_money(full.max())}). Revenue rises every autumn "
                   f"(Sep–Nov) ahead of Christmas. The last month is partial, so its drop is not real.",
    })
    summary["monthly_revenue"] = {d.strftime("%Y-%m"): round(float(v), 2) for d, v in monthly.items()}
    summary["last_month_is_partial"] = bool(partial)
    summary["peak_month"] = best.strftime("%Y-%m")

    # 2. Top products by revenue. Real product codes start with a digit (e.g. 85123A);
    # codes like POST, M (Manual), DOT are postage and adjustments, not products.
    is_product = df["StockCode"].astype(str).str.match(r"^\d")
    non_product_revenue = float(df.loc[~is_product, "TotalPrice"].sum())
    top_products = df[is_product].groupby("Description")["TotalPrice"].sum().nlargest(10)
    _barh(top_products, "Top 10 products by revenue", out_dir / "top_products.png")
    charts.append({"title": "Top products", "file": "top_products.png",
                   "caption": f"#1: {top_products.index[0]} ({_money(top_products.iloc[0])}). "
                              f"Postage and manual adjustment lines ({_money(non_product_revenue)}) "
                              f"are left out of this chart."})
    summary["top_products"] = {k: round(float(v), 2) for k, v in top_products.items()}
    summary["non_product_revenue"] = round(non_product_revenue, 2)

    # 3. Top countries, with and without the UK
    by_country = df.groupby("Country")["TotalPrice"].sum().sort_values(ascending=False)
    uk_share = float(by_country.get("United Kingdom", 0) / by_country.sum())
    _barh(by_country.head(10), "Top 10 countries by revenue", out_dir / "top_countries.png")
    _barh(by_country.drop("United Kingdom", errors="ignore").head(10),
          "Top 10 countries by revenue, without the UK", out_dir / "top_countries_no_uk.png")
    charts.append({"title": "Top countries", "file": "top_countries.png",
                   "caption": f"The UK brings {uk_share:.0%} of revenue, so it hides every other country."})
    charts.append({"title": "Top countries without the UK", "file": "top_countries_no_uk.png",
                   "caption": "Without the UK the export markets become visible."})
    summary["uk_revenue_share"] = round(uk_share, 4)
    summary["top_countries_excl_uk"] = {
        k: round(float(v), 2) for k, v in by_country.drop("United Kingdom", errors="ignore").head(10).items()
    }

    # 4. Revenue concentration across customers (Lorenz-style curve)
    per_customer = df.groupby("Customer ID")["TotalPrice"].sum().sort_values(ascending=False)
    cum_share = per_customer.cumsum() / per_customer.sum()
    cust_share = (pd.Series(range(1, len(per_customer) + 1)) / len(per_customer)).values
    top10 = float(cum_share.iloc[max(int(len(per_customer) * 0.10) - 1, 0)])
    top20 = float(cum_share.iloc[max(int(len(per_customer) * 0.20) - 1, 0)])
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(cust_share * 100, cum_share.values * 100, color=BLUE, linewidth=2)
    ax.plot([0, 100], [0, 100], color=MUTED, linewidth=1, linestyle=":")
    ax.axvline(20, color=GRID, linewidth=1)
    ax.annotate(f"top 20% of customers = {top20:.0%} of revenue", (20, top20 * 100),
                textcoords="offset points", xytext=(8, -18), fontsize=8, color=MUTED)
    ax.set_xlabel("% of customers (biggest first)")
    ax.set_ylabel("% of revenue")
    ax.set_title("Revenue concentration across customers", loc="left")
    fig.tight_layout()
    fig.savefig(out_dir / "revenue_concentration.png")
    plt.close(fig)
    charts.append({"title": "Revenue concentration", "file": "revenue_concentration.png",
                   "caption": f"Top 10% of customers bring {top10:.0%} of revenue, top 20% bring {top20:.0%}."})
    summary["revenue_share_top10pct_customers"] = round(top10, 4)
    summary["revenue_share_top20pct_customers"] = round(top20, 4)
    summary["customers"] = int(len(per_customer))
    summary["total_revenue"] = round(float(per_customer.sum()), 2)
    return charts, summary


def write_html(charts: list[dict], img_dir: Path, path: Path, intro: str) -> None:
    """Gather the charts into one HTML file. Images are embedded so the file stands alone."""
    blocks = []
    for c in charts:
        data = base64.b64encode((img_dir / c["file"]).read_bytes()).decode()
        blocks.append(
            f'<section><h2>{html.escape(c["title"])}</h2>'
            f'<img src="data:image/png;base64,{data}" alt="{html.escape(c["title"])}">'
            f'<p>{html.escape(c["caption"])}</p></section>'
        )
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RetailPulse EDA</title>
<style>
body {{ font-family: system-ui, sans-serif; color: {TEXT}; background: #fff; max-width: 900px;
       margin: 0 auto; padding: 24px 16px; line-height: 1.5; }}
h1 {{ margin-bottom: 4px; }} .intro {{ color: {MUTED}; }}
section {{ margin: 32px 0; }} h2 {{ font-size: 1.1rem; }}
img {{ max-width: 100%; height: auto; }} p {{ color: {MUTED}; }}
</style></head><body>
<h1>RetailPulse: exploratory analysis</h1>
<p class="intro">{html.escape(intro)}</p>
{''.join(blocks)}
</body></html>"""
    path.write_text(page, encoding="utf-8")

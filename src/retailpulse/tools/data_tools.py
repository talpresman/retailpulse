"""Tools for Crew 1 (Data Analyst). Each tool computes in Python, writes files,
and returns a short text summary for the agent."""
import json

from crewai.tools import BaseTool

from retailpulse import config
from retailpulse.core import cleaning, contract, eda


def _error(e: Exception) -> str:
    return f"ERROR: {type(e).__name__}: {e}"


class CleanDataTool(BaseTool):
    name: str = "clean_data"
    description: str = (
        "Loads the raw Online Retail II data, applies the cleaning rules, and saves "
        "clean_data.csv and cleaning_summary.json. Returns how many rows each step removed."
    )

    def _run(self) -> str:
        try:
            raw = cleaning.load_raw(config.RAW_XLSX, config.RAW_CACHE)
            df, summary = cleaning.clean(raw)
            config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
            df.to_csv(config.CLEAN_DATA, index=False)
            config.CLEANING_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        except Exception as e:  # report to the agent instead of crashing the crew
            return _error(e)
        lines = [f"- {s['step']}: removed {s['rows_removed']:,}" for s in summary["steps"]]
        return (
            f"Cleaned data saved to {config.CLEAN_DATA.name}.\n"
            f"Rows in: {summary['rows_in']:,}, rows out: {summary['rows_out']:,}.\n"
            + "\n".join(lines)
            + f"\nCustomers: {summary['customers']:,}, invoices: {summary['invoices']:,}, "
              f"dates {summary['date_min']} to {summary['date_max']}."
        )


class EdaReportTool(BaseTool):
    name: str = "make_eda_report"
    description: str = (
        "Creates the EDA charts (monthly revenue, top products, top countries with and "
        "without the UK, revenue concentration) into eda_report.html and saves the key "
        "numbers to eda_summary.json. Returns the main findings."
    )

    def _run(self) -> str:
        try:
            df = cleaning.load_clean(config.CLEAN_DATA)
            img_dir = config.OUTPUTS_DIR / "eda"
            charts, summary = eda.make_eda(df, img_dir)
            eda.write_html(
                charts, img_dir, config.EDA_REPORT,
                intro=f"{len(df):,} clean transaction lines, {summary['customers']:,} customers, "
                      f"{df['InvoiceDate'].min():%d %b %Y} to {df['InvoiceDate'].max():%d %b %Y}.",
            )
            config.EDA_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        except Exception as e:
            return _error(e)
        return "EDA report saved to eda_report.html. Findings:\n" + "\n".join(
            f"- {c['title']}: {c['caption']}" for c in charts
        )


class ReadAnalysisSummaryTool(BaseTool):
    name: str = "read_analysis_summary"
    description: str = (
        "Returns the cleaning summary and the EDA key numbers as JSON text. "
        "Use it to write insights based on real numbers."
    )

    def _run(self) -> str:
        try:
            cleaning_summary = json.loads(config.CLEANING_SUMMARY.read_text(encoding="utf-8"))
            eda_summary = json.loads(config.EDA_SUMMARY.read_text(encoding="utf-8"))
        except Exception as e:
            return _error(e)
        return json.dumps({"cleaning": cleaning_summary, "eda": eda_summary}, indent=1)


class DatasetContractTool(BaseTool):
    name: str = "write_dataset_contract"
    description: str = (
        "Writes dataset_contract.json (schema, allowed values, assumptions, constraints, "
        "and the churn cutoff definition) and checks the clean data against it."
    )

    def _run(self) -> str:
        try:
            df = cleaning.load_clean(config.CLEAN_DATA)
            c = contract.build_contract(
                df, config.CUTOFF_DATE, config.CHURN_WINDOW_DAYS, config.ACTIVE_LOOKBACK_DAYS
            )
            config.CONTRACT.write_text(json.dumps(c, indent=2), encoding="utf-8")
            errors = contract.validate_contract(c) + contract.validate_data(df, c)
        except Exception as e:
            return _error(e)
        churn = c["churn_definition"]
        status = "Clean data matches the contract." if not errors else "PROBLEMS: " + "; ".join(errors)
        return (
            f"Contract saved to dataset_contract.json. Cutoff {churn['cutoff_date']}, "
            f"churn window {churn['window_days']} days (until {churn['window_end']}), "
            f"population active since {churn['active_from']}, "
            f"data ends {churn['data_end']}. {len(c['allowed_values']['Country'])} countries. {status}"
        )

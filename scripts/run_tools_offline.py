"""Run every tool and both checks in Flow order, without agents or an LLM.

Useful to check the numbers on the real data without spending API credit:
    uv run python scripts/run_tools_offline.py
"""
import time

from retailpulse import checks
from retailpulse.tools.data_tools import (
    CleanDataTool, DatasetContractTool, EdaReportTool, ReadAnalysisSummaryTool,
)
from retailpulse.tools.ml_tools import BuildFeaturesTool, EvaluationReportTool, TrainModelTool


def step(name, fn):
    t = time.time()
    out = fn()
    print(f"\n=== {name} ({time.time() - t:.1f}s)\n{out}")
    return out


step("Data Engineer: clean_data", CleanDataTool().run)
step("EDA Analyst: make_eda_report", EdaReportTool().run)
step("Business Analyst: write_dataset_contract", DatasetContractTool().run)
summary = ReadAnalysisSummaryTool().run()
print(f"\n=== Business Analyst: read_analysis_summary -> {len(summary)} characters of JSON")
print("    (insights.md is written by the LLM, so it is skipped here)")

errors = step("CHECK 1: clean data vs contract", checks.check_contract)
if errors:
    raise SystemExit("contract check failed")

step("Feature Engineer: build_features", BuildFeaturesTool().run)
errors = step("CHECK 2: features before training", checks.check_features)
if errors:
    raise SystemExit("features check failed")

step("Model Trainer: train_model", TrainModelTool().run)
step("Model Evaluator: write_evaluation_reports", EvaluationReportTool().run)
print("\nMissing outputs:", checks.missing_outputs())

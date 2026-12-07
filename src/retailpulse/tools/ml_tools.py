"""Tools for Crew 2 (Data Scientist). Each tool computes in Python, writes files,
and returns a short text summary for the agent."""
import json

import pandas as pd
from crewai.tools import BaseTool

from retailpulse import config
from retailpulse.core import cleaning, features, modeling, reports


def _error(e: Exception) -> str:
    return f"ERROR: {type(e).__name__}: {e}"


class BuildFeaturesTool(BaseTool):
    name: str = "build_features"
    description: str = (
        "Builds customer-level RFM features from transactions before the cutoff date, "
        "and the churn label (no purchase in the 90 days after the cutoff). Saves features.csv."
    )

    def _run(self) -> str:
        try:
            df = cleaning.load_clean(config.CLEAN_DATA)
            feats = features.build_features(
                df, config.CUTOFF_DATE, config.CHURN_WINDOW_DAYS, config.ID_COLUMN
            )
            feats.to_csv(config.FEATURES, index=False)
        except Exception as e:
            return _error(e)
        rate = feats[config.LABEL_COLUMN].mean()
        return (
            f"Features saved to features.csv: {len(feats):,} customers active before "
            f"{config.CUTOFF_DATE}, churn rate {rate:.1%}. Columns: "
            f"{', '.join(config.FEATURE_COLUMNS)}, label '{config.LABEL_COLUMN}'.\n"
            f"Medians: {feats[config.FEATURE_COLUMNS].median().round(1).to_dict()}"
        )


class TrainModelTool(BaseTool):
    name: str = "train_model"
    description: str = (
        "Trains a Logistic Regression churn model on features.csv (stratified 80/20 split, "
        "random_state=42), saves model.pkl and metrics.json. Returns the test metrics."
    )

    def _run(self) -> str:
        try:
            feats = pd.read_csv(config.FEATURES)
            model, metrics = modeling.train_and_evaluate(
                feats, config.FEATURE_COLUMNS, config.LABEL_COLUMN,
                config.RANDOM_STATE, config.TEST_SIZE,
            )
            modeling.save_model(model, config.MODEL, {
                "feature_columns": config.FEATURE_COLUMNS,
                "cutoff_date": config.CUTOFF_DATE,
                "window_days": config.CHURN_WINDOW_DAYS,
                "metrics": metrics,
            })
            config.METRICS.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        except Exception as e:
            return _error(e)
        return (
            f"Model saved to model.pkl ({metrics['model']}). Test set ({metrics['n_test']} customers): "
            f"ROC-AUC {metrics['roc_auc']}, F1 {metrics['f1']}, precision {metrics['precision']}, "
            f"recall {metrics['recall']}."
        )


class EvaluationReportTool(BaseTool):
    name: str = "write_evaluation_reports"
    description: str = (
        "Writes evaluation_report.md (metrics, confusion matrix) and model_card.md "
        "(purpose, data, cutoff definition, metrics, limitations, ethics) from metrics.json."
    )

    def _run(self) -> str:
        try:
            metrics = json.loads(config.METRICS.read_text(encoding="utf-8"))
            churn = json.loads(config.CONTRACT.read_text(encoding="utf-8"))["churn_definition"]
            n_customers = len(pd.read_csv(config.FEATURES, usecols=[config.ID_COLUMN]))
            config.EVALUATION_REPORT.write_text(
                reports.evaluation_report(metrics, churn), encoding="utf-8"
            )
            config.MODEL_CARD.write_text(
                reports.model_card(metrics, churn, n_customers, config.FEATURE_COLUMNS),
                encoding="utf-8",
            )
        except Exception as e:
            return _error(e)
        cm = metrics["confusion_matrix"]
        return (
            "Saved evaluation_report.md and model_card.md. "
            f"Confusion matrix: TN {cm['tn']}, FP {cm['fp']}, FN {cm['fn']}, TP {cm['tp']}. "
            f"Test churn rate {metrics['churn_rate_test']:.1%}."
        )

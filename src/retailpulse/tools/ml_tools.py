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
        "for customers active in the 365 days before it, and the churn label (no purchase "
        "in the 90 days after the cutoff). Saves features.csv."
    )

    def _run(self) -> str:
        try:
            df = cleaning.load_clean(config.CLEAN_DATA)
            feats = features.build_features(
                df, config.CUTOFF_DATE, config.CHURN_WINDOW_DAYS,
                config.ACTIVE_LOOKBACK_DAYS, config.ID_COLUMN,
            )
            feats.to_csv(config.FEATURES, index=False)
        except Exception as e:
            return _error(e)
        rate = feats[config.LABEL_COLUMN].mean()
        return (
            f"Features saved to features.csv: {len(feats):,} customers active in the "
            f"{config.ACTIVE_LOOKBACK_DAYS} days before {config.CUTOFF_DATE}, "
            f"churn rate {rate:.1%}. Columns: "
            f"{', '.join(config.FEATURE_COLUMNS)}, label '{config.LABEL_COLUMN}'.\n"
            f"Medians: {feats[config.FEATURE_COLUMNS].median().round(1).to_dict()}"
        )


class TrainModelTool(BaseTool):
    name: str = "train_model"
    description: str = (
        "Trains Logistic Regression and Random Forest on features.csv, picks the best by "
        "5-fold cross-validated ROC-AUC on the training set, saves it to model.pkl and all "
        "results to metrics.json. Returns the comparison."
    )

    def _run(self) -> str:
        try:
            feats = pd.read_csv(config.FEATURES)
            model, results = modeling.compare_models(
                feats, config.FEATURE_COLUMNS, config.LABEL_COLUMN, config.MODEL_NAMES,
                config.RANDOM_STATE, config.TEST_SIZE, config.CV_FOLDS, config.TIE_MARGIN,
            )
            modeling.save_model(model, config.MODEL, {
                "model_name": results["best_model"],
                "feature_columns": config.FEATURE_COLUMNS,
                "cutoff_date": config.CUTOFF_DATE,
                "window_days": config.CHURN_WINDOW_DAYS,
                "active_lookback_days": config.ACTIVE_LOOKBACK_DAYS,
                "results": results,
            })
            config.METRICS.write_text(json.dumps(results, indent=2), encoding="utf-8")
        except Exception as e:
            return _error(e)
        lines = [
            f"- {name}: CV ROC-AUC {m['cv_roc_auc_mean']} ± {m['cv_roc_auc_std']}; test ROC-AUC "
            f"{m['test']['roc_auc']}, F1 {m['test']['f1']}, precision {m['test']['precision']}, "
            f"recall {m['test']['recall']}"
            for name, m in results["models"].items()
        ]
        return (
            f"Selected {results['best_model']}, saved to model.pkl. {results['selection_note']}\n"
            + "\n".join(lines)
        )


class EvaluationReportTool(BaseTool):
    name: str = "write_evaluation_reports"
    description: str = (
        "Writes evaluation_report.md (model comparison, confusion matrices, feature importance) "
        "and model_card.md (purpose, data, cutoff and population, metrics, limitations, ethics) "
        "from metrics.json."
    )

    def _run(self) -> str:
        try:
            results = json.loads(config.METRICS.read_text(encoding="utf-8"))
            churn = json.loads(config.CONTRACT.read_text(encoding="utf-8"))["churn_definition"]
            n_customers = len(pd.read_csv(config.FEATURES, usecols=[config.ID_COLUMN]))
            config.EVALUATION_REPORT.write_text(
                reports.evaluation_report(results, churn), encoding="utf-8"
            )
            config.MODEL_CARD.write_text(
                reports.model_card(results, churn, n_customers, config.FEATURE_COLUMNS),
                encoding="utf-8",
            )
        except Exception as e:
            return _error(e)
        best = results["best_model"]
        cm = results["models"][best]["test"]["confusion_matrix"]
        top = list(results["models"][best]["feature_importance"])[:3]
        return (
            f"Saved evaluation_report.md and model_card.md. Selected model: {best}. "
            f"Its confusion matrix: TN {cm['tn']}, FP {cm['fp']}, FN {cm['fn']}, TP {cm['tp']}. "
            f"Top features: {', '.join(top)}. Test churn rate {results['churn_rate_test']:.1%}."
        )

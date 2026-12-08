"""Project-wide settings: paths, churn definition and constants.

Everything that more than one module needs lives here, so it is defined once.
Code reads these values as `config.NAME` at call time, which lets tests point
the paths at a temporary folder.
"""
from pathlib import Path

# src/retailpulse/config.py -> parents[2] is the repository root
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"
LOGS_DIR = ROOT / "logs"

# Raw data (gitignored). The parquet file is a fast cache of the two Excel sheets.
RAW_XLSX = DATA_DIR / "online_retail_II.xlsx"
RAW_CACHE = DATA_DIR / "raw_combined.parquet"

# Crew 1 outputs
CLEAN_DATA = OUTPUTS_DIR / "clean_data.csv"
CLEANING_SUMMARY = OUTPUTS_DIR / "cleaning_summary.json"
EDA_REPORT = OUTPUTS_DIR / "eda_report.html"
EDA_SUMMARY = OUTPUTS_DIR / "eda_summary.json"
INSIGHTS = OUTPUTS_DIR / "insights.md"
CONTRACT = OUTPUTS_DIR / "dataset_contract.json"

# Crew 2 outputs
FEATURES = OUTPUTS_DIR / "features.csv"
MODEL = OUTPUTS_DIR / "model.pkl"
METRICS = OUTPUTS_DIR / "metrics.json"
EVALUATION_REPORT = OUTPUTS_DIR / "evaluation_report.md"
MODEL_CARD = OUTPUTS_DIR / "model_card.md"

# Reproducibility
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Churn definition (mandatory rule 1).
# RFM uses only transactions before CUTOFF_DATE.
# churn = 1 if the customer made no purchase in the CHURN_WINDOW_DAYS after it.
# The data ends on 2011-12-09, so the 90-day window (until 2011-12-08) fits inside it.
CUTOFF_DATE = "2011-09-09"
CHURN_WINDOW_DAYS = 90
# Population: only customers with a purchase in the 365 days before the cutoff.
# Customers who left long ago are not "about to churn": they already left.
ACTIVE_LOOKBACK_DAYS = 365

# Models compared in stage 3, ordered from simplest to most complex.
# The winner is chosen by cross-validated ROC-AUC on the training set only; the test
# set is used once, for the final report. If a simpler model is within TIE_MARGIN of
# the best CV score, it is a tie and the simpler model wins.
MODEL_NAMES = ["LogisticRegression", "RandomForest"]
CV_FOLDS = 5
TIE_MARGIN = 0.01

FEATURE_COLUMNS = [
    "recency_days",     # days from the last purchase to the cutoff
    "frequency",        # number of distinct invoices before the cutoff
    "monetary",         # total spend before the cutoff
    "tenure_days",      # days from the first purchase to the cutoff
    "avg_order_value",  # monetary / frequency
]
LABEL_COLUMN = "churn"
ID_COLUMN = "customer_id"

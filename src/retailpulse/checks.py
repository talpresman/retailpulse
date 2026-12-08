"""The two gates the Flow runs between the crews.

Each returns a list of problems; an empty list means the run may continue.
They never raise, so a failed check stops the Flow cleanly instead of crashing it.
"""
import json

import pandas as pd

from retailpulse import config
from retailpulse.core import cleaning, contract, features


def check_contract() -> list[str]:
    """Gate 1 (after Crew 1): the clean data matches dataset_contract.json."""
    for path in (config.CLEAN_DATA, config.CONTRACT):
        if not path.exists():
            return [f"missing file: {path.name}"]
    try:
        c = json.loads(config.CONTRACT.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        return [f"dataset_contract.json is not valid JSON: {e}"]
    errors = contract.validate_contract(c)
    if errors:
        return errors
    try:
        df = cleaning.load_clean(config.CLEAN_DATA)
    except Exception as e:
        return [f"cannot read clean_data.csv: {type(e).__name__}: {e}"]
    return contract.validate_data(df, c)


def check_features() -> list[str]:
    """Gate 2 (before training): features.csv has every feature and a valid label."""
    if not config.FEATURES.exists():
        return [f"missing file: {config.FEATURES.name}"]
    try:
        df = pd.read_csv(config.FEATURES)
    except Exception as e:
        return [f"cannot read features.csv: {type(e).__name__}: {e}"]
    return features.check_features(df, config.FEATURE_COLUMNS, config.LABEL_COLUMN)


def missing_outputs() -> list[str]:
    """Final step: names of expected output files that were not created."""
    expected = [
        config.CLEAN_DATA, config.CLEANING_SUMMARY, config.EDA_REPORT, config.INSIGHTS,
        config.CONTRACT, config.FEATURES, config.MODEL, config.METRICS,
        config.EVALUATION_REPORT, config.MODEL_CARD,
    ]
    return [p.name for p in expected if not p.exists()]

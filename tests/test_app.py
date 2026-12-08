"""Runs the real Streamlit app headless (no browser) on the real outputs/ files.

Skipped when the Flow has not been run yet, because the app reads its outputs.
The customer IDs below come from the real data with cutoff 2011-09-09.
"""
from pathlib import Path

import pytest

from retailpulse import config

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")

pytestmark = pytest.mark.skipif(
    not (config.FEATURES.exists() and config.MODEL.exists() and config.CLEAN_DATA.exists()),
    reason="run the Flow first (crewai run)",
)


def run_app(customer_id=None):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=120).run()
    if customer_id is not None:
        at.number_input[0].set_value(customer_id).run()
    assert not at.exception, at.exception
    return at


def test_app_loads_all_tabs():
    at = run_app()
    assert [t.label for t in at.tabs] == ["Insights & EDA", "Model comparison", "Churn prediction"]
    assert "Clean rows" in [m.label for m in at.metric]


def test_prediction_for_customer_in_population():
    at = run_app(12346)  # in the population, churned
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Churn probability"].endswith("%")
    assert metrics["What really happened"] == "Churned"


@pytest.mark.parametrize("customer, text", [
    (12366, "more than 365 days before the cutoff"),
    (12367, "after the cutoff"),
    (99999, "does not appear"),
])
def test_customers_outside_population_get_an_explanation(customer, text):
    at = run_app(customer)
    assert any(text in w.value for w in at.warning)

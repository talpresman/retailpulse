"""End-to-end Flow tests without an LLM.

The crews are replaced by fakes that call the same real tools the agents would call,
so the Flow's order, its two checks, and its clean stop are tested for real.
"""
import pandas as pd
import pytest

import retailpulse.main as main
from retailpulse import config
from retailpulse.tools.data_tools import CleanDataTool, DatasetContractTool, EdaReportTool
from retailpulse.tools.ml_tools import BuildFeaturesTool, EvaluationReportTool, TrainModelTool


class FakeResult:
    raw = "fake crew output"


class FakeCrew:
    def __init__(self, *steps):
        self.steps = steps

    def kickoff(self, inputs=None):
        for step in self.steps:
            out = step()
            assert not str(out).startswith("ERROR"), out
        return FakeResult()


def write_insights():
    config.INSIGHTS.write_text("# Business insights\n", encoding="utf-8")


def break_clean_data():
    df = pd.read_csv(config.CLEAN_DATA)
    df.loc[0, "Quantity"] = -1
    df.to_csv(config.CLEAN_DATA, index=False)


def crash():
    raise RuntimeError("LLM is down")


def drop_feature():
    pd.read_csv(config.FEATURES).drop(columns=["monetary"]).to_csv(config.FEATURES, index=False)


def install_fakes(monkeypatch, crew1_extra=(), features_extra=()):
    crew1 = (CleanDataTool().run, EdaReportTool().run, DatasetContractTool().run, write_insights,
             *crew1_extra)

    class FakeDataAnalystCrew:
        def crew(self):
            return FakeCrew(*crew1)

    class FakeDataScientistCrew:
        def feature_crew(self):
            return FakeCrew(BuildFeaturesTool().run, *features_extra)

        def modeling_crew(self):
            return FakeCrew(TrainModelTool().run, EvaluationReportTool().run)

    monkeypatch.setattr(main, "DataAnalystCrew", FakeDataAnalystCrew)
    monkeypatch.setattr(main, "DataScientistCrew", FakeDataScientistCrew)


@pytest.fixture
def project(tmp_project, big_raw):
    big_raw.to_parquet(config.RAW_CACHE, index=False)  # the clean tool reads this cache
    return tmp_project


def run_flow():
    flow = main.RetailPulseFlow()
    flow.kickoff()
    return flow.state, (config.LOGS_DIR / "flow_run.log").read_text(encoding="utf-8")


def test_happy_path_creates_every_output(project, monkeypatch):
    install_fakes(monkeypatch)
    state, log = run_flow()
    assert state.status == "success", log
    assert main.checks.missing_outputs() == []
    assert "CHECK PASSED (contract)" in log and "CHECK PASSED (features)" in log


def test_broken_contract_stops_cleanly(project, monkeypatch):
    install_fakes(monkeypatch, crew1_extra=(break_clean_data,))
    state, log = run_flow()  # must not raise
    assert state.status == "stopped" and state.failed_check == "contract"
    assert "CHECK FAILED (contract): 1 rows have Quantity <= 0" in log
    assert "Run STOPPED at the contract check" in log
    assert not config.FEATURES.exists()  # Crew 2 never ran


def test_crashing_crew_stops_cleanly(project, monkeypatch):
    install_fakes(monkeypatch)

    class CrashingCrew:
        def crew(self):
            return FakeCrew(crash)

    monkeypatch.setattr(main, "DataAnalystCrew", CrashingCrew)
    state, log = run_flow()
    assert state.status == "stopped"
    assert "crashed: RuntimeError: LLM is down" in log
    assert "missing file: clean_data.csv" in log


def test_missing_feature_stops_before_training(project, monkeypatch):
    install_fakes(monkeypatch, features_extra=(drop_feature,))
    state, log = run_flow()
    assert state.status == "stopped" and state.failed_check == "features"
    assert "features are missing columns: ['monetary']" in log
    assert not config.MODEL.exists()  # training never ran

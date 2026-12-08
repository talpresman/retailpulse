#!/usr/bin/env python
"""RetailPulse Flow: which customers are likely to churn?

Order: Crew 1 -> contract check -> Crew 2 features -> features check
       -> Crew 2 training + evaluation -> output check.
A failed check routes to stop_run, which logs the reason and ends the run cleanly.
Run with:  crewai run   (or  uv run kickoff)
"""
import logging
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel

from crewai.flow import Flow, listen, or_, router, start

from retailpulse import checks, config
from retailpulse.crews.data_analyst_crew.data_analyst_crew import DataAnalystCrew
from retailpulse.crews.data_scientist_crew.data_scientist_crew import DataScientistCrew

load_dotenv(config.ROOT / ".env")
log = logging.getLogger("retailpulse")


def setup_logging() -> None:
    """Log to the console and to logs/flow_run.log (kept in the repo)."""
    if log.handlers:
        return
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.FileHandler(config.LOGS_DIR / "flow_run.log", encoding="utf-8"),
                    logging.StreamHandler()):
        handler.setFormatter(fmt)
        log.addHandler(handler)
    log.setLevel(logging.INFO)


class RetailPulseState(BaseModel):
    cutoff_date: str = config.CUTOFF_DATE
    window_days: int = config.CHURN_WINDOW_DAYS
    lookback_days: int = config.ACTIVE_LOOKBACK_DAYS
    status: str = "running"
    failed_check: str = ""
    errors: list[str] = []


class RetailPulseFlow(Flow[RetailPulseState]):

    def _kickoff(self, name: str, crew) -> None:
        """Run a crew. If it crashes, log it; the next check will then stop the run."""
        log.info("START %s", name)
        try:
            result = crew.kickoff(inputs={
                "cutoff_date": self.state.cutoff_date,
                "window_days": self.state.window_days,
                "lookback_days": self.state.lookback_days,
            })
            log.info("DONE %s: %s", name, str(result.raw)[:300].replace("\n", " "))
        except Exception as e:
            log.error("%s crashed: %s: %s", name, type(e).__name__, e)

    def _gate(self, name: str, errors: list[str], ok: str, failed: str) -> str:
        if errors:
            self.state.failed_check = name
            self.state.errors = errors
            for err in errors:
                log.error("CHECK FAILED (%s): %s", name, err)
            return failed
        log.info("CHECK PASSED (%s)", name)
        return ok

    @start()
    def run_data_analyst_crew(self):
        setup_logging()
        log.info("=== RetailPulse run: cutoff %s, window %s days, population active %s days before",
                 self.state.cutoff_date, self.state.window_days, self.state.lookback_days)
        self._kickoff("Crew 1 (Data Analyst)", DataAnalystCrew().crew())

    @router(run_data_analyst_crew)
    def check_contract(self) -> Literal["contract_ok", "contract_failed"]:
        return self._gate("contract", checks.check_contract(), "contract_ok", "contract_failed")

    @listen("contract_ok")
    def run_feature_engineering(self):
        self._kickoff("Crew 2, phase 1 (Feature Engineer)", DataScientistCrew().feature_crew())

    @router(run_feature_engineering)
    def check_features(self) -> Literal["features_ok", "features_failed"]:
        return self._gate("features", checks.check_features(), "features_ok", "features_failed")

    @listen("features_ok")
    def run_modeling(self):
        self._kickoff("Crew 2, phase 2 (Model Trainer + Evaluator)",
                      DataScientistCrew().modeling_crew())

    @listen(run_modeling)
    def finish(self):
        missing = checks.missing_outputs()
        if missing:
            self.state.status = "incomplete"
            log.error("Run finished but outputs are missing: %s", missing)
        else:
            self.state.status = "success"
            log.info("Run finished. All outputs are in %s", config.OUTPUTS_DIR)
        return self.state.status

    @listen(or_("contract_failed", "features_failed"))
    def stop_run(self):
        self.state.status = "stopped"
        log.error("Run STOPPED at the %s check. Fix the problems above and run again.",
                  self.state.failed_check)
        return self.state.status


def kickoff():
    RetailPulseFlow().kickoff()


def plot():
    RetailPulseFlow().plot()


if __name__ == "__main__":
    kickoff()

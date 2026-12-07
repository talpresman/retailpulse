"""Crew 2: Data Scientist. Three agents run in order: features -> training -> evaluation.

The Flow must check the features BEFORE training, so this crew can be run in
two phases: feature_crew() first, then (if the check passed) modeling_crew().
crew() still runs all three tasks in one go.
"""
from crewai import Agent, Crew, Process, Task
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.project import CrewBase, agent, crew, task

from retailpulse import config
from retailpulse.crews.llm import make_llm
from retailpulse.tools.ml_tools import BuildFeaturesTool, EvaluationReportTool, TrainModelTool


@CrewBase
class DataScientistCrew:
    """Data Scientist crew"""

    agents: list[BaseAgent]
    tasks: list[Task]

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    @agent
    def feature_engineer(self) -> Agent:
        return Agent(
            config=self.agents_config["feature_engineer"],  # type: ignore[index]
            tools=[BuildFeaturesTool()], llm=make_llm(), max_iter=5, verbose=True,
        )

    @agent
    def model_trainer(self) -> Agent:
        return Agent(
            config=self.agents_config["model_trainer"],  # type: ignore[index]
            tools=[TrainModelTool()], llm=make_llm(), max_iter=5, verbose=True,
        )

    @agent
    def model_evaluator(self) -> Agent:
        return Agent(
            config=self.agents_config["model_evaluator"],  # type: ignore[index]
            tools=[EvaluationReportTool()], llm=make_llm(), max_iter=5, verbose=True,
        )

    @task
    def feature_task(self) -> Task:
        return Task(config=self.tasks_config["feature_task"])  # type: ignore[index]

    @task
    def training_task(self) -> Task:
        return Task(config=self.tasks_config["training_task"])  # type: ignore[index]

    @task
    def evaluation_task(self) -> Task:
        return Task(config=self.tasks_config["evaluation_task"])  # type: ignore[index]

    def _crew(self, agents: list, tasks: list, log_name: str) -> Crew:
        return Crew(
            agents=agents,
            tasks=tasks,
            process=Process.sequential,
            verbose=True,
            output_log_file=str(config.LOGS_DIR / log_name),
        )

    def feature_crew(self) -> Crew:
        """Phase 1: Feature Engineer only."""
        return self._crew([self.feature_engineer()], [self.feature_task()],
                          "data_scientist_crew_features.txt")

    def modeling_crew(self) -> Crew:
        """Phase 2: Model Trainer, then Model Evaluator."""
        return self._crew([self.model_trainer(), self.model_evaluator()],
                          [self.training_task(), self.evaluation_task()],
                          "data_scientist_crew_modeling.txt")

    @crew
    def crew(self) -> Crew:
        return self._crew(self.agents, self.tasks, "data_scientist_crew.txt")

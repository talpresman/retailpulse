"""Crew 1: Data Analyst. Three agents run in order: clean -> EDA -> insights + contract."""
from crewai import Agent, Crew, Process, Task
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.project import CrewBase, agent, crew, task

from retailpulse import config
from retailpulse.crews.llm import make_llm
from retailpulse.tools.data_tools import (
    CleanDataTool, DatasetContractTool, EdaReportTool, ReadAnalysisSummaryTool,
)


@CrewBase
class DataAnalystCrew:
    """Data Analyst crew"""

    agents: list[BaseAgent]
    tasks: list[Task]

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    @agent
    def data_engineer(self) -> Agent:
        return Agent(
            config=self.agents_config["data_engineer"],  # type: ignore[index]
            tools=[CleanDataTool()], llm=make_llm(), max_iter=5, verbose=True,
        )

    @agent
    def eda_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config["eda_analyst"],  # type: ignore[index]
            tools=[EdaReportTool()], llm=make_llm(), max_iter=5, verbose=True,
        )

    @agent
    def business_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config["business_analyst"],  # type: ignore[index]
            tools=[DatasetContractTool(), ReadAnalysisSummaryTool()],
            llm=make_llm(), max_iter=6, verbose=True,
        )

    @task
    def cleaning_task(self) -> Task:
        return Task(config=self.tasks_config["cleaning_task"])  # type: ignore[index]

    @task
    def eda_task(self) -> Task:
        return Task(config=self.tasks_config["eda_task"])  # type: ignore[index]

    @task
    def insights_task(self) -> Task:
        return Task(
            config=self.tasks_config["insights_task"],  # type: ignore[index]
            output_file=str(config.INSIGHTS),
        )

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
            output_log_file=str(config.LOGS_DIR / "data_analyst_crew.txt"),
        )

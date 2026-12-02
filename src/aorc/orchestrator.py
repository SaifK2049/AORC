"""Coordinate a fixed planner, parallel specialists, and synthesizer workflow."""

from concurrent.futures import ThreadPoolExecutor

from .agents import Planner, Specialist, Synthesizer
from .models import Analysis, Plan, Report


class Orchestrator:
    def __init__(self, planner: Planner, technical: Specialist, security: Specialist,
                 synthesizer: Synthesizer) -> None:
        self.planner, self.technical, self.security, self.synthesizer = (
            planner, technical, security, synthesizer
        )

    def run(self, question: str) -> Report:
        question = question.strip()
        if not question:
            raise ValueError("Please provide a non-empty business question.")
        plan = Plan.model_validate(self.planner.plan(question))
        with ThreadPoolExecutor(max_workers=2) as executor:
            technical_future = executor.submit(self.technical.analyze, question, plan.technical_task)
            security_future = executor.submit(self.security.analyze, question, plan.security_task)
            technical = Analysis.model_validate(technical_future.result())
            security = Analysis.model_validate(security_future.result())
        if technical.domain != "technical" or security.domain != "security":
            raise ValueError("A specialist returned an unexpected domain.")
        return Report.model_validate(self.synthesizer.synthesize(question, technical, security))

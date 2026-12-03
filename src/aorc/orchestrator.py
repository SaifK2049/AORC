"""Coordinate a fixed planner, parallel specialists, and synthesizer workflow."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable

from .agents import Planner, Specialist, Synthesizer
from .models import Analysis, Plan, Report


class Orchestrator:
    def __init__(self, planner: Planner, technical: Specialist, security: Specialist,
                 synthesizer: Synthesizer) -> None:
        self.planner, self.technical, self.security, self.synthesizer = (
            planner, technical, security, synthesizer
        )

    def run(self, question: str, progress: Callable[[int, str], None] | None = None) -> Report:
        def update(completed: int, message: str) -> None:
            if progress is not None:
                progress(completed, message)

        question = question.strip()
        if not question:
            raise ValueError("Please provide a non-empty business question.")
        update(0, "Planner is analyzing the question and assigning tasks.")
        plan = Plan.model_validate(self.planner.plan(question))
        update(1, "Planner finished; technical and security specialists are starting in parallel.")
        with ThreadPoolExecutor(max_workers=2) as executor:
            technical_future = executor.submit(self.technical.analyze, question, plan.technical_task)
            security_future = executor.submit(self.security.analyze, question, plan.security_task)
            domains = {technical_future: "technical", security_future: "security"}
            results: dict[str, Analysis] = {}
            for future in as_completed(domains):
                domain = domains[future]
                try:
                    result = Analysis.model_validate(future.result())
                    if result.domain != domain:
                        raise ValueError("A specialist returned an unexpected domain.")
                except Exception:
                    update(1 + len(results), f"{domain.capitalize()} specialist failed; waiting for any other running specialist to finish.")
                    raise
                results[domain] = result
                remaining = set(domains.values()) - results.keys()
                message = f"{domain.capitalize()} specialist finished."
                if remaining:
                    message += f" {next(iter(remaining)).capitalize()} specialist is still running."
                update(1 + len(results), message)
        update(3, "Synthesizer is preparing the final report.")
        report = Report.model_validate(self.synthesizer.synthesize(
            question, results["technical"], results["security"]
        ))
        update(4, "Report complete.")
        return report

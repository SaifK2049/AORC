"""Coordinate a fixed planner, parallel specialists, and synthesizer workflow."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

from .agents import Planner, Specialist, Synthesizer
from .models import Analysis, Plan, Report


class Orchestrator:
    def __init__(
        self,
        planner: Planner,
        technical: Specialist,
        security: Specialist,
        synthesizer: Synthesizer,
    ) -> None:
        self.planner, self.technical, self.security, self.synthesizer = (
            planner,
            technical,
            security,
            synthesizer,
        )

    def run(
        self, question: str, progress: Callable[[int, str], None] | None = None
    ) -> Report:
        def update(completed: int, message: str) -> None:
            if progress is not None:
                progress(completed, message)

        question = question.strip()
        if not question:
            raise ValueError("Please provide a non-empty business question.")
        update(0, "Planner is analyzing the question and assigning tasks.")
        plan = Plan.model_validate(self.planner.plan(question))
        statuses = {"technical": "starting", "security": "starting"}
        status_lock = Lock()

        def specialist_status(domain: str, status: str) -> None:
            with status_lock:
                statuses[domain] = status
                completed = 1 + sum(value == "finished" for value in statuses.values())
                update(
                    completed,
                    f"Technical: {statuses['technical']} | Security: {statuses['security']}",
                )

        def analyze(domain: str, specialist: Specialist, task: str) -> Analysis:
            specialist_status(domain, "working")
            try:
                result = Analysis.model_validate(specialist.analyze(question, task))
                if result.domain != domain:
                    raise ValueError("A specialist returned an unexpected domain.")
            except Exception:
                specialist_status(domain, "failed")
                raise
            specialist_status(domain, "finished")
            return result

        update(1, "Technical: starting | Security: starting")
        with ThreadPoolExecutor(max_workers=2) as executor:
            technical_future = executor.submit(
                analyze, "technical", self.technical, plan.technical_task
            )
            security_future = executor.submit(
                analyze, "security", self.security, plan.security_task
            )
            technical = technical_future.result()
            security = security_future.result()
        update(3, "Synthesizer is preparing the final report.")
        report = Report.model_validate(
            self.synthesizer.synthesize(question, technical, security)
        )
        update(4, "Report complete.")
        return report

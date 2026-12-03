"""Command-line entry point for AORC."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .models import Report


class ProgressDisplay:
    """Show actual completed agent calls and periodically report elapsed time."""

    def __init__(self, interval: float = 10.0):
        self.started = time.monotonic()
        self.interval = interval
        self.stopped = threading.Event()
        self.lock = threading.Lock()
        self.current: tuple[int, str] | None = None
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stopped.set()
        self.thread.join()

    def update(self, completed: int, message: str) -> None:
        with self.lock:
            self.current = (completed, message)
            self._print(completed, message)

    def _print(self, completed: int, message: str) -> None:
        elapsed = int(time.monotonic() - self.started)
        print(f"[{completed}/4 agents complete | {elapsed}s elapsed] {message}",
              file=sys.stderr, flush=True)

    def _heartbeat(self) -> None:
        while not self.stopped.wait(self.interval):
            with self.lock:
                if self.current is not None:
                    self._print(*self.current)


def render(report: Report) -> str:
    sections = [("Key Risks", report.key_risks),
                ("Recommended Mitigations", report.recommended_mitigations),
                ("Open Questions", report.open_questions)]
    output = ["Summary\n" + report.summary]
    for heading, items in sections:
        output.append(heading + "\n" + ("\n".join(f"- {item}" for item in items) if items else "- None identified."))
    return "\n\n".join(output)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze business risks with specialist agents.")
    parser.add_argument("question", help="The business question to analyze")
    args = parser.parse_args()
    if not args.question.strip():
        parser.error("question must not be empty")
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        print("Error: set OPENAI_API_KEY before running the assistant.", file=sys.stderr)
        return 1
    try:
        with ProgressDisplay() as progress:
            progress.update(0, "Starting application and loading model client.")
            from .agents import PlannerAgent, SpecialistAgent, SynthesizerAgent
            from .llm import OpenAILLM
            from .orchestrator import Orchestrator

            llm = OpenAILLM(api_key, os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
            workflow = Orchestrator(PlannerAgent(llm), SpecialistAgent(llm, "technical"),
                                    SpecialistAgent(llm, "security"), SynthesizerAgent(llm))
            report = workflow.run(args.question, progress=progress.update)
        print(render(report))
        return 0
    except Exception as exc:
        # Avoid echoing provider response bodies or credentials to a terminal or log.
        print(f"Error: analysis failed ({type(exc).__name__}). Check model access and input, then retry.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

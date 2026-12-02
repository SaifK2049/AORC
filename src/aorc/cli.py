"""Command-line entry point for AORC."""

import argparse
import os
import sys

from .agents import PlannerAgent, SpecialistAgent, SynthesizerAgent
from .llm import OpenAILLM
from .orchestrator import Orchestrator
from .models import Report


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
        llm = OpenAILLM(api_key, os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
        workflow = Orchestrator(PlannerAgent(llm), SpecialistAgent(llm, "technical"),
                                SpecialistAgent(llm, "security"), SynthesizerAgent(llm))
        print(render(workflow.run(args.question)))
        return 0
    except Exception as exc:
        # Avoid echoing provider response bodies or credentials to a terminal or log.
        print(f"Error: analysis failed ({type(exc).__name__}). Check model access and input, then retry.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

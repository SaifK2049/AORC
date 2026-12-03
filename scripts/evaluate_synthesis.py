"""Run controlled synthesis examples for human review; makes two live API calls."""

import json
import os
import sys
from pathlib import Path

from aorc.agents import SynthesizerAgent
from aorc.llm import OpenAILLM
from aorc.models import Analysis


def main() -> int:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        print("Set OPENAI_API_KEY before running the live evaluation.", file=sys.stderr)
        return 1
    cases_path = (
        Path(__file__).resolve().parent.parent / "tests/fixtures/synthesis_cases.json"
    )
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    llm = OpenAILLM(key, os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    synthesizer = SynthesizerAgent(llm)
    try:
        for case in cases:
            print(f"\n=== {case['name']} ===", flush=True)
            print(f"Review: {case['review']}", flush=True)
            report = synthesizer.synthesize(
                case["question"],
                Analysis.model_validate(case["technical"]),
                Analysis.model_validate(case["security"]),
            )
            print(report.model_dump_json(indent=2), flush=True)
    except Exception as exc:
        from aorc.cli import error_message

        print(f"Evaluation failed: {error_message(exc)}", file=sys.stderr)
        return 1
    finally:
        print(llm.usage_summary(), file=sys.stderr)
    print(
        "\nReview the results against each check above; this script does not judge semantic quality."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Verify live-evaluation inputs are passed to the synthesizer intact."""

import json
import unittest
from pathlib import Path
from unittest.mock import Mock

from aorc.agents import SynthesizerAgent
from aorc.models import Analysis, Report


class SynthesisEvaluationTests(unittest.TestCase):
    def test_controlled_examples_preserve_both_specialist_findings(self):
        path = Path(__file__).parent / "fixtures/synthesis_cases.json"
        cases = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(cases), 2)
        client = Mock()
        client.generate.return_value = Report(
            summary="Example",
            key_risks=[],
            recommended_mitigations=[],
            open_questions=[],
        )
        for case in cases:
            with self.subTest(case=case["name"]):
                technical = Analysis.model_validate(case["technical"])
                security = Analysis.model_validate(case["security"])
                SynthesizerAgent(client).synthesize(
                    case["question"], technical, security
                )
                prompt, payload, response_type = client.generate.call_args.args
                self.assertIn("Merge risks", prompt)
                self.assertIn("do not list incompatible actions", prompt)
                self.assertEqual(
                    json.loads(payload),
                    {
                        "question": case["question"],
                        "technical": technical.model_dump(),
                        "security": security.model_dump(),
                    },
                )
                self.assertIs(response_type, Report)

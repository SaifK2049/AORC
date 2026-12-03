import threading
import unittest
from unittest.mock import Mock

from pydantic import ValidationError

from aorc.agents import PlannerAgent, SpecialistAgent, SynthesizerAgent
from aorc.models import Analysis, Finding, Plan, Report
from aorc.orchestrator import Orchestrator


def analysis(domain):
    return Analysis(
        domain=domain,
        findings=[
            Finding(
                risk="Risk", severity="high", reasoning="Reason", mitigation="Control"
            )
        ],
        assumptions=[],
        open_questions=[],
    )


def report():
    return Report(
        summary="Summary",
        key_risks=["Risk"],
        recommended_mitigations=["Control"],
        open_questions=[],
    )


class OrchestratorTests(unittest.TestCase):
    def setUp(self):
        self.planner, self.technical, self.security, self.synthesizer = (
            Mock(),
            Mock(),
            Mock(),
            Mock(),
        )
        self.workflow = Orchestrator(
            self.planner, self.technical, self.security, self.synthesizer
        )
        self.planner.plan.return_value = Plan(
            technical_task="Assess accuracy", security_task="Assess access"
        )
        self.technical.analyze.return_value = analysis("technical")
        self.security.analyze.return_value = analysis("security")
        self.synthesizer.synthesize.return_value = report()

    def test_routes_both_results_to_synthesizer(self):
        result = self.workflow.run("  Review documents  ")
        self.assertEqual(result, report())
        self.planner.plan.assert_called_once_with("Review documents")
        self.technical.analyze.assert_called_once_with(
            "Review documents", "Assess accuracy"
        )
        self.security.analyze.assert_called_once_with(
            "Review documents", "Assess access"
        )
        self.synthesizer.synthesize.assert_called_once_with(
            "Review documents", analysis("technical"), analysis("security")
        )

    def test_specialists_run_concurrently(self):
        barrier = threading.Barrier(2, timeout=2)

        def execute(domain):
            def run(question, task):
                barrier.wait()
                return analysis(domain)

            return run

        self.technical.analyze.side_effect = execute("technical")
        self.security.analyze.side_effect = execute("security")
        self.assertEqual(self.workflow.run("question"), report())

    def test_progress_reports_completion_as_specialists_finish(self):
        security_finished = threading.Event()

        def technical(question, task):
            self.assertTrue(security_finished.wait(timeout=2))
            return analysis("technical")

        self.technical.analyze.side_effect = technical
        messages = []

        def progress(completed, message):
            messages.append((completed, message))
            if "Security: finished" in message:
                security_finished.set()

        self.assertEqual(self.workflow.run("question", progress=progress), report())
        self.assertIn((1, "Technical: starting | Security: starting"), messages)
        self.assertTrue(any("Technical: working" in message for _, message in messages))
        self.assertTrue(any("Security: working" in message for _, message in messages))
        self.assertTrue(
            any(
                "Technical: working | Security: finished" in message
                for _, message in messages
            )
        )
        self.assertIn((3, "Technical: finished | Security: finished"), messages)
        self.assertTrue(
            all(
                "Planner finished" not in message
                for count, message in messages
                if count >= 1
            )
        )
        self.assertEqual(messages[-1], (4, "Report complete."))

    def test_progress_does_not_claim_success_on_failure(self):
        self.planner.plan.side_effect = TimeoutError("timeout")
        messages = []
        with self.assertRaises(TimeoutError):
            self.workflow.run(
                "question",
                progress=lambda count, message: messages.append((count, message)),
            )
        self.assertEqual(
            messages, [(0, "Planner is analyzing the question and assigning tasks.")]
        )

    def test_empty_input_and_invalid_plan_stop_before_specialists(self):
        with self.assertRaises(ValueError):
            self.workflow.run(" ")
        self.planner.plan.assert_not_called()
        self.planner.plan.return_value = {
            "technical_task": " ",
            "security_task": "security",
        }
        with self.assertRaises(ValidationError):
            self.workflow.run("question")
        self.technical.analyze.assert_not_called()

    def test_specialist_failure_stops_synthesis(self):
        self.security.analyze.side_effect = TimeoutError("timeout")
        with self.assertRaises(TimeoutError):
            self.workflow.run("question")
        self.synthesizer.synthesize.assert_not_called()

    def test_wrong_specialist_domain_stops_synthesis(self):
        self.technical.analyze.return_value = analysis("security")
        with self.assertRaises(ValueError):
            self.workflow.run("question")
        self.synthesizer.synthesize.assert_not_called()

    def test_invalid_final_report_is_rejected(self):
        self.synthesizer.synthesize.return_value = {"summary": " "}
        with self.assertRaises(ValidationError):
            self.workflow.run("question")

    def test_full_workflow_with_fake_llm(self):
        class FakeLLM:
            def generate(self, system, user, response_type):
                if response_type is Plan:
                    return Plan(
                        technical_task="technical work", security_task="security work"
                    )
                if response_type is Analysis:
                    return analysis(
                        "technical"
                        if "technical risk specialist" in system
                        else "security"
                    )
                return report()

        fake = FakeLLM()
        workflow = Orchestrator(
            PlannerAgent(fake),
            SpecialistAgent(fake, "technical"),
            SpecialistAgent(fake, "security"),
            SynthesizerAgent(fake),
        )
        self.assertEqual(workflow.run("What are the risks?"), report())


class ContractTests(unittest.TestCase):
    def test_rejects_invalid_fields_and_domains(self):
        with self.assertRaises(ValidationError):
            Finding(risk="  ", severity="high", reasoning="x", mitigation="x")
        with self.assertRaises(ValidationError):
            Finding(risk="x", severity="critical", reasoning="x", mitigation="x")
        with self.assertRaises(ValidationError):
            Analysis(domain="legal", findings=[], assumptions=[], open_questions=[])
        with self.assertRaises(ValidationError):
            Plan(technical_task="x", security_task="y", extra="z")

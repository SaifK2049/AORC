import io
import os
import sys
import threading
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from aorc.cli import ProgressDisplay, main


class NotifyingStream(io.StringIO):
    def __init__(self):
        super().__init__()
        self.lines_written = 0
        self.heartbeat_seen = threading.Event()

    def write(self, text):
        result = super().write(text)
        if text == "\n":
            self.lines_written += 1
            if self.lines_written >= 2:
                self.heartbeat_seen.set()
        return result


class ProgressDisplayTests(unittest.TestCase):
    def test_waiting_update_repeats_until_stopped(self):
        stream = NotifyingStream()
        with redirect_stderr(stream):
            with ProgressDisplay(interval=0.01) as display:
                display.update(1, "Specialists running.")
                self.assertTrue(stream.heartbeat_seen.wait(timeout=2))
            self.assertFalse(display.thread.is_alive())
        self.assertIn("[1/4 agents complete |", stream.getvalue())
        self.assertGreaterEqual(stream.getvalue().count("Specialists running."), 2)

    def test_cli_prints_startup_before_creating_model_client(self):
        stderr, stdout = io.StringIO(), io.StringIO()

        class FakeLLM:
            def __init__(self, *args):
                assert "Starting application" in stderr.getvalue()

        class FakeAgent:
            def __init__(self, *args):
                pass

        class FakeWorkflow:
            def __init__(self, *args):
                pass

            def run(self, question, progress):
                progress(4, "Report complete.")
                from aorc.models import Report

                return Report(
                    summary="Summary",
                    key_risks=[],
                    recommended_mitigations=[],
                    open_questions=[],
                )

        modules = {
            "aorc.agents": types.SimpleNamespace(
                PlannerAgent=FakeAgent,
                SpecialistAgent=FakeAgent,
                SynthesizerAgent=FakeAgent,
            ),
            "aorc.llm": types.SimpleNamespace(OpenAILLM=FakeLLM),
            "aorc.orchestrator": types.SimpleNamespace(Orchestrator=FakeWorkflow),
        }
        with (
            patch.dict(sys.modules, modules),
            patch.dict(os.environ, {"OPENAI_API_KEY": "test"}),
            patch.object(sys, "argv", ["aorc", "question"]),
            redirect_stderr(stderr),
            redirect_stdout(stdout),
        ):
            self.assertEqual(main(), 0)
        self.assertIn("[0/4 agents complete", stderr.getvalue())
        self.assertIn("[4/4 agents complete", stderr.getvalue())
        self.assertIn("Summary", stdout.getvalue())

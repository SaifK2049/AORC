"""Agent interfaces and model-backed implementations."""

import json
from typing import Protocol

from .agents_prompts import PLANNER_PROMPT, SYNTHESIZER_PROMPT, specialist_prompt
from .llm import LLMClient
from .models import Analysis, Domain, Plan, Report


class Planner(Protocol):
    def plan(self, question: str) -> Plan: ...


class Specialist(Protocol):
    def analyze(self, question: str, task: str) -> Analysis: ...


class Synthesizer(Protocol):
    def synthesize(
        self, question: str, technical: Analysis, security: Analysis
    ) -> Report: ...


class PlannerAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def plan(self, question: str) -> Plan:
        return self.llm.generate(
            PLANNER_PROMPT,
            question,
            Plan,
        )


class SpecialistAgent:
    def __init__(self, llm: LLMClient, domain: Domain):
        self.llm, self.domain = llm, domain

    def analyze(self, question: str, task: str) -> Analysis:
        return self.llm.generate(
            specialist_prompt(self.domain),
            json.dumps({"question": question, "task": task}),
            Analysis,
        )


class SynthesizerAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def synthesize(
        self, question: str, technical: Analysis, security: Analysis
    ) -> Report:
        return self.llm.generate(
            SYNTHESIZER_PROMPT,
            json.dumps(
                {
                    "question": question,
                    "technical": technical.model_dump(),
                    "security": security.model_dump(),
                }
            ),
            Report,
        )

"""Validated contracts for all agent handoffs."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Domain = Literal["technical", "security"]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", revalidate_instances="always")


class Plan(Contract):
    technical_task: NonEmpty
    security_task: NonEmpty


class Finding(Contract):
    risk: NonEmpty
    severity: Literal["low", "medium", "high"]
    reasoning: NonEmpty
    mitigation: NonEmpty


class Analysis(Contract):
    domain: Domain
    findings: list[Finding]
    assumptions: list[NonEmpty]
    open_questions: list[NonEmpty]


class Report(Contract):
    summary: NonEmpty
    key_risks: list[NonEmpty]
    recommended_mitigations: list[NonEmpty]
    open_questions: list[NonEmpty]

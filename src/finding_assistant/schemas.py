from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Finding(BaseModel):
    title: str = Field(description="A concise title for the issue found in the FAQ evidence")
    severity: Literal["low", "medium", "high", "critical"]
    evidence: str = Field(description="Specific evidence from the retrieved FAQ text")
    recommendation: str = Field(description="An actionable recommendation supported by the FAQ")


class FindingDecision(BaseModel):
    finding: Finding | None = Field(
        default=None,
        description="A finding only when the retrieved evidence supports a real issue",
    )
    explanation: str


class RequestClassification(BaseModel):
    document_question: bool = Field(
        description="True for a FAQ question or a follow-up to an earlier FAQ question"
    )
    reasoning: str


class GroundingValidation(BaseModel):
    supported: bool
    answer_supported: bool
    finding_supported: bool
    explanation: str
    cited_pages: list[int] = Field(default_factory=list)


class Report(BaseModel):
    question: str
    route: Literal["retrieve", "no_retrieval"]
    answer: str
    finding: Finding | None
    validation: GroundingValidation
    retrieved_pages: list[int] = Field(default_factory=list)
    search_called: bool

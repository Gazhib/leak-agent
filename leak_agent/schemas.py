"""Structured output for paper-to-code verification."""

from typing import Literal

from pydantic import BaseModel, Field

from .analysis.evidence import Evidence


class Citation(BaseModel):
    excerpt: int
    line: int


class Assessment(BaseModel):
    flag: int | None
    verdict: Literal["confirmed", "false_positive", "uncertain"]
    category: str
    severity: Literal["none", "low", "medium", "high", "critical"]
    confidence: float = Field(ge=0, le=1)
    explanation: str
    paper_discrepancy: str | None
    citations: list[Citation] = Field(min_length=1)


class Review(BaseModel):
    assessments: list[Assessment]


class InitialReview(Review):
    requested_excerpts: list[int] = Field(max_length=4)


class AuditReport(Review):
    evidence: dict[int, Evidence]
    additional_excerpts: list[int] = Field(default_factory=list)
    follow_up_error: str | None = None

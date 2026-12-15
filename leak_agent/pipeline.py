"""Run paper ingestion, repository triage, static analysis, and optional verification."""

from dataclasses import dataclass, field
from pathlib import Path
from tempfile import mkdtemp

from .analysis.evidence import Finding
from .analysis.reconstruction import reconstruct_splits
from .analysis.rules import analyze_files
from .analysis.splits import SplitAudit, audit_saved_splits
from .metrics import ReviewCall
from .paper.parsing import PaperSummary, parse_paper
from .repository.discovery import triage_repository
from .repository.fetch import checkout_revision
from .schemas import AuditReport
from .verification.verifier import verify_repository


@dataclass(frozen=True)
class RepositoryResult:
    url: str
    checkout_path: Path
    candidates: list[Path] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    error: str | None = None
    audit: AuditReport | None = None
    audit_error: str | None = None
    split_audit: SplitAudit = field(default_factory=SplitAudit)
    review_calls: list[ReviewCall] = field(default_factory=list)
    revision: str | None = None


@dataclass(frozen=True)
class PipelineResult:
    paper: PaperSummary
    repositories: list[RepositoryResult]


def run_pipeline(
    paper_path: str | Path, checkout_root: str | Path, *, audit_model: str | None = None,
) -> PipelineResult:
    """Analyze each linked repository and verify it when an audit model is supplied."""
    paper = parse_paper(paper_path)
    if not paper["repository_urls"]:
        return PipelineResult(paper, [])

    root = Path(checkout_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    run_directory = Path(mkdtemp(prefix="audit-", dir=root))

    repositories = []
    for index, url in enumerate(paper["repository_urls"], start=1):
        checkout = run_directory / str(index)
        try:
            candidates = triage_repository(url, checkout)
        except (OSError, RuntimeError, ValueError) as error:
            repositories.append(RepositoryResult(url, checkout, error=str(error)))
            continue

        findings = analyze_files(candidates, repository_root=checkout)
        split_audit = audit_saved_splits(checkout)
        reconstruct_splits(checkout, candidates, split_audit)
        audit = audit_error = None
        review_calls: list[ReviewCall] = []
        if audit_model:
            try:
                audit = verify_repository(
                    paper["sections"], checkout, candidates, findings, audit_model, split_audit=split_audit,
                    review_calls=review_calls,
                )
            except (OSError, SyntaxError, ValueError) as error:
                audit_error = str(error)
        repositories.append(RepositoryResult(
            url, checkout, candidates, findings, audit=audit, audit_error=audit_error, split_audit=split_audit,
            review_calls=review_calls, revision=checkout_revision(checkout),
        ))
    return PipelineResult(paper, repositories)

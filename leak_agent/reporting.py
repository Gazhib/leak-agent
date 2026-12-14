"""Save per-paper audit reports from the command line."""

from dataclasses import asdict
import json
from pathlib import Path

from .metrics import summarize
from .pipeline import RepositoryResult
from .schemas import AuditReport


def _final_verdict(repositories: list[RepositoryResult], model: str | None) -> str:
    if any(pair.shared_distinct_records for repo in repositories for pair in repo.split_audit.comparisons):
        return "confirmed_leakage"
    if not model:
        return "not_verified"

    audits = [repository.audit for repository in repositories if repository.audit is not None]
    verdicts = {assessment.verdict for audit in audits for assessment in audit.assessments}
    if "confirmed" in verdicts:
        return "confirmed_leakage"
    if not audits or len(audits) < len(repositories) or "uncertain" in verdicts:
        return "inconclusive"
    return "no_confirmed_leakage"


def _serialize(value: object) -> str | dict:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, AuditReport):
        return value.model_dump(mode="json")
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write_report(
    destination: Path, paper: Path, repositories: list[RepositoryResult],
    *, model: str | None, error: str | None, elapsed_seconds: float | None = None,
) -> str:
    """Write a JSON report and return its paper-level verdict."""
    verdict = _final_verdict(repositories, model)
    payload = {
        "paper": str(paper),
        "audit_model": model,
        "metrics": summarize([call for repo in repositories for call in repo.review_calls], elapsed_seconds),
        "final_verdict": verdict,
        "error": error,
        "repositories": [asdict(repository) for repository in repositories],
    }
    temporary = destination.with_suffix(".tmp")
    try:
        temporary.write_text(json.dumps(payload, default=_serialize, indent=2) + "\n", encoding="utf-8")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return verdict

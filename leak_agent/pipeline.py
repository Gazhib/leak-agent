"""Run paper ingestion, repository triage, and static analysis."""

from dataclasses import dataclass, field
from pathlib import Path
from tempfile import mkdtemp

from .analysis.evidence import Finding
from .analysis.rules import analyze_files
from .paper.parsing import PaperSummary, parse_paper
from .repository.discovery import triage_repository


@dataclass(frozen=True)
class RepositoryResult:
    url: str
    checkout_path: Path
    candidates: list[Path] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    error: str | None = None


@dataclass(frozen=True)
class PipelineResult:
    paper: PaperSummary
    repositories: list[RepositoryResult]


def run_pipeline(paper_path: str | Path, checkout_root: str | Path) -> PipelineResult:
    """Analyze each linked repository and retain its checkout for review."""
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
        repositories.append(RepositoryResult(url, checkout, candidates, findings))
    return PipelineResult(paper, repositories)

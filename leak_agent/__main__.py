"""Audit one or more papers from the command line."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import mkdtemp
from time import perf_counter

from dotenv import load_dotenv
from pypdf.errors import PdfReadError

from .pipeline import run_pipeline
from .reporting import write_report

DEFAULT_PAPERS_DIRECTORY = Path(__file__).resolve().parent / "papers"


def expand_papers(paths: list[Path]) -> list[Path]:
    """Replace each directory with the PDF files directly inside it, sorted by name."""
    papers = []
    for path in paths:
        if path.is_dir():
            papers.extend(sorted(
                (child for child in path.iterdir() if child.is_file() and child.suffix.lower() == ".pdf"),
                key=lambda child: child.name.lower(),
            ))
        else:
            papers.append(path)
    return papers


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m leak_agent", description="Audit repositories linked from PDF or LaTeX papers.",
    )
    parser.add_argument(
        "papers", nargs="*", type=Path, metavar="PAPER",
        help="PDF or LaTeX file, or a directory of PDFs (default: every PDF in leak_agent/papers)",
    )
    parser.add_argument("--checkout-root", type=Path, default=Path("checkouts"), help="repository checkout directory")
    parser.add_argument("--results-root", type=Path, default=Path("results"), help="directory for paper reports")
    parser.add_argument("--static-only", action="store_true", help="skip OpenAI verification")
    args = parser.parse_args(argv)
    args.papers = expand_papers(args.papers or [DEFAULT_PAPERS_DIRECTORY])
    if not args.papers:
        parser.error("no PDF files found")

    try:
        args.results_root.mkdir(parents=True, exist_ok=True)
        report_directory = Path(mkdtemp(prefix="audit-", dir=args.results_root))
    except OSError as error:
        parser.exit(1, f"Could not create results directory: {error}\n")

    model = None
    if not args.static_only:
        load_dotenv(".env")
        model = os.getenv("LEAK_AUDIT_MODEL")
    print(f"Audit model: {model}" if model else "Running static analysis only.", flush=True)

    failed = False
    for index, paper in enumerate(args.papers, start=1):
        print(f"\n{paper}", flush=True)
        repositories = []
        paper_error = None
        started = perf_counter()
        try:
            repositories = run_pipeline(paper, args.checkout_root, audit_model=model).repositories
        except (OSError, PdfReadError, ValueError) as error:
            paper_error = str(error)
        else:
            if not repositories:
                paper_error = "No GitHub or GitLab repository links found."
        elapsed_seconds = perf_counter() - started
        if paper_error is not None:
            print(paper_error, file=sys.stderr)
            failed = True
        for repository in repositories:
            print(f"{repository.url} ({len(repository.findings)} static flags)", flush=True)
            if not repository.error and not repository.split_audit.comparisons:
                print("  No comparable saved or reconstructed splits found.")
            for pair in repository.split_audit.comparisons:
                origin = "saved"
                unit = "record"
                if replay := pair.reconstruction:
                    origin = f"reconstructed from {replay.source}"
                    unit = replay.record_key
                print(f"  {' / '.join(pair.splits)} ({origin}): {pair.shared_distinct_records} shared {unit}s")
                if pair.shared_distinct_products is not None:
                    print(f"    {pair.shared_distinct_products} shared raw product strings")
            if repository.split_audit.skipped:
                print(f"  {len(repository.split_audit.skipped)} saved split files skipped. See the report for details.")
            for path, reason in repository.split_audit.reconstruction_skipped.items():
                print(f"  Split reconstruction skipped for {path}: {reason}")
            for finding in repository.findings:
                cell = f" cell {finding.split.cell}" if finding.split.cell is not None else ""
                print(f"  {finding.path}{cell}:{finding.split.line}  {finding.rule}")
            if error := repository.error or repository.audit_error:
                print(error, file=sys.stderr)
                failed = True
            elif repository.audit is not None:
                print(json.dumps(repository.audit.model_dump(mode="json"), indent=2))
            elif model:
                print("No source evidence available for verification.")
                failed = True

        report_path = report_directory / f"{index:02d}-{paper.stem}.json"
        try:
            verdict = write_report(
                report_path, paper, repositories, model=model, error=paper_error, elapsed_seconds=elapsed_seconds,
            )
        except OSError as error:
            print(f"Could not save {report_path}: {error}", file=sys.stderr)
            failed = True
        else:
            print(f"Final verdict: {verdict}\nSaved report: {report_path}", flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())

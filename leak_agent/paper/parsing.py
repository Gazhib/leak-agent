"""Extract relevant excerpts and repository URLs from academic papers."""

from pathlib import Path
from typing import TypedDict

from pypdf import PdfReader

from .links import extract_repo_urls
from .sections import extract_sections


class PaperSummary(TypedDict):
    sections: dict[str, str]
    repository_urls: list[str]


def extract_pdf_text(path: str | Path) -> str:
    """Return the PDF's embedded text in page order."""
    with Path(path).open("rb") as stream:
        reader = PdfReader(stream)
        return "\n\n".join(page.extract_text() for page in reader.pages)


def extract_pdf_repo_urls(path: str | Path) -> list[str]:
    """Return the repository URLs found in the PDF's text."""
    return extract_repo_urls(extract_pdf_text(path))


def parse_paper(path: str | Path) -> PaperSummary:
    """Summarize a local PDF or UTF-8 LaTeX source file."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        text = extract_pdf_text(path)
    elif suffix == ".tex":
        text = path.read_text(encoding="utf-8")
    else:
        raise ValueError("Expected a .pdf or .tex paper")

    return {"sections": extract_sections(text), "repository_urls": extract_repo_urls(text)}

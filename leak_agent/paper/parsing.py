"""Extract text and repository URLs from academic PDFs."""

from pathlib import Path

from pypdf import PdfReader

from .links import extract_repo_urls


def extract_pdf_text(path: str | Path) -> str:
    """Return the PDF's embedded text in page order."""
    with Path(path).open("rb") as stream:
        reader = PdfReader(stream)
        return "\n\n".join(page.extract_text() for page in reader.pages)


def extract_pdf_repo_urls(path: str | Path) -> list[str]:
    """Return the repository URLs found in the PDF's text."""
    return extract_repo_urls(extract_pdf_text(path))

"""Extract relevant excerpts and repository URLs from academic papers."""

from collections.abc import Iterator
from pathlib import Path
from typing import TypedDict

from pypdf import PdfReader
from pypdf.generic import DictionaryObject

from .links import extract_repo_urls
from .sections import extract_sections


class PaperSummary(TypedDict):
    sections: dict[str, str]
    repository_urls: list[str]


def _annotation_urls(reader: PdfReader) -> Iterator[str]:
    for page in reader.pages:
        for reference in page.annotations or ():
            annotation = reference.get_object()
            if not isinstance(annotation, DictionaryObject) or annotation.get("/Subtype") != "/Link":
                continue
            action = annotation["/A"] if "/A" in annotation else None
            if isinstance(action, DictionaryObject) and isinstance(uri := action.get("/URI"), str):
                yield uri


def _read_pdf(path: str | Path, *, include_links: bool = False) -> tuple[str, list[str]]:
    with Path(path).open("rb") as stream:
        reader = PdfReader(stream)
        text = "\n\n".join(page.extract_text() for page in reader.pages)
        if not include_links:
            return text, []
        return text, extract_repo_urls("\n".join((text, *_annotation_urls(reader))))


def extract_pdf_text(path: str | Path) -> str:
    """Return the PDF's embedded text in page order."""
    return _read_pdf(path)[0]


def extract_pdf_repo_urls(path: str | Path) -> list[str]:
    """Return the repository URLs found in the PDF's text and link annotations."""
    return _read_pdf(path, include_links=True)[1]


def parse_paper(path: str | Path) -> PaperSummary:
    """Summarize a local PDF or UTF-8 LaTeX source file."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        text, repository_urls = _read_pdf(path, include_links=True)
    elif suffix == ".tex":
        text = path.read_text(encoding="utf-8")
        repository_urls = extract_repo_urls(text)
    else:
        raise ValueError("Expected a .pdf or .tex paper")

    return {"sections": extract_sections(text), "repository_urls": repository_urls}

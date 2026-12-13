from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from pypdf import PdfWriter
from pypdf.annotations import Link

from leak_agent.paper.links import extract_repo_urls
from leak_agent.paper.parsing import extract_pdf_repo_urls, parse_paper


class ExtractRepoUrlsTests(TestCase):
    def test_extracts_github_repository(self):
        text = "The implementation is available at https://github.com/example/model."

        self.assertEqual(extract_repo_urls(text), ["https://github.com/example/model"])

    def test_deduplicates_repositories_in_order_of_appearance(self):
        text = (
            "Code is at https://github.com/example/model. "
            "The evaluation scripts are at (https://gitlab.com/research/team/eval). "
            "See https://github.com/example/model for setup instructions."
        )

        self.assertEqual(
            extract_repo_urls(text),
            ["https://github.com/example/model", "https://gitlab.com/research/team/eval"],
        )

    def test_returns_empty_list_without_repository_links(self):
        text = (
            "The appendix is at https://example.org/project/code. "
            "See the authors' profile at https://github.com/example "
            "and related work at https://github.com/topics/machine-learning."
        )

        self.assertEqual(extract_repo_urls(text), [])


class ParsePaperTests(TestCase):
    def test_finds_repository_in_pdf_annotations_without_visible_link_text(self):
        with TemporaryDirectory() as directory:
            paper = Path(directory) / "linked.pdf"
            writer = PdfWriter()
            writer.add_blank_page(width=100, height=100)
            for url in ("https://github.com/owner/model", "https://github.com/owner/model/tree/main"):
                writer.add_annotation(0, Link(rect=(0, 0, 50, 10), url=url))
            writer.write(paper)

            expected = ["https://github.com/owner/model"]
            self.assertEqual(extract_pdf_repo_urls(paper), expected)
            self.assertEqual(parse_paper(paper), {"sections": {}, "repository_urls": expected})

    def test_summarizes_latex_source(self):
        with TemporaryDirectory() as directory:
            paper = Path(directory) / "paper.tex"
            paper.write_text(
                "\\section{Introduction}\nCode at \\url{https://github.com/example/model}.\n"
                "\\section{Methods}\nWe fit the model.\n"
                "\\subsection{Data Preprocessing}\nWe normalize the inputs.\n"
                "\\section{Datasets}\nWe use two datasets.\n"
                "\\section{Experiments}\nWe evaluate accuracy.\n"
                "\\section{Conclusion}\nSee future work.\n",
                encoding="utf-8",
            )

            self.assertEqual(parse_paper(paper), {
                "sections": {
                    "methodology": "We fit the model.\n\\subsection{Data Preprocessing}\nWe normalize the inputs.",
                    "preprocessing": "We normalize the inputs.",
                    "dataset": "We use two datasets.",
                    "experiments": "We evaluate accuracy.",
                },
                "repository_urls": ["https://github.com/example/model"],
            })

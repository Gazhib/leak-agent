from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from leak_agent.paper.links import extract_repo_urls
from leak_agent.paper.parsing import parse_paper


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

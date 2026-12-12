from unittest import TestCase

from leak_agent.paper.links import extract_repo_urls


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

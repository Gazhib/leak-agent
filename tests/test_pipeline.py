from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from leak_agent.pipeline import run_pipeline


class RunPipelineTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.paper = root / "study.tex"
        self.checkouts = root / "checkouts"

    def write_paper(self, *urls):
        links = "\n".join(f"\\url{{{url}}}" for url in urls)
        self.paper.write_text(
            f"\\section{{Methods}}\nWe use a holdout split.\n{links}",
            encoding="utf-8",
        )

    def clone_fixture(self, url, destination):
        destination.mkdir()
        (destination / "train.py").write_text(
            "scaled = scaler.fit_transform(X)\n"
            "train, test = train_test_split(scaled)\n",
            encoding="utf-8",
        )
        return destination

    def test_runs_all_three_stages_for_each_linked_repository(self):
        urls = ("https://github.com/owner/model", "https://gitlab.com/group/model")
        self.write_paper(*urls)
        with patch("leak_agent.repository.discovery.clone_repository", self.clone_fixture):
            result = run_pipeline(self.paper, self.checkouts)

        self.assertIn("We use a holdout split.", result.paper["sections"]["methodology"])
        self.assertEqual([repository.url for repository in result.repositories], list(urls))
        first, second = result.repositories
        self.assertNotEqual(first.checkout_path, second.checkout_path)
        for repository in result.repositories:
            with self.subTest(url=repository.url):
                self.assertIsNone(repository.error)
                self.assertEqual(repository.candidates, [repository.checkout_path / "train.py"])
                (finding,) = repository.findings
                self.assertEqual(finding.path, repository.candidates[0])
                self.assertEqual((finding.transform.line, finding.split.line), (1, 2))
                self.assertTrue(finding.path.is_file())

    def test_returns_a_paper_without_links_without_creating_a_checkout(self):
        self.write_paper()
        result = run_pipeline(self.paper, self.checkouts)

        self.assertEqual(result.paper["repository_urls"], [])
        self.assertEqual(result.repositories, [])
        self.assertFalse(self.checkouts.exists())

    def test_preserves_a_repository_error_and_continues(self):
        unavailable = "https://github.com/owner/unavailable"
        available = "https://github.com/owner/model"
        self.write_paper(unavailable, available)

        def clone(url, destination):
            if url == unavailable:
                raise RuntimeError("Clone failed")
            return self.clone_fixture(url, destination)

        with patch("leak_agent.repository.discovery.clone_repository", clone):
            failed, succeeded = run_pipeline(self.paper, self.checkouts).repositories

        self.assertEqual(failed.url, unavailable)
        self.assertEqual(failed.error, "Clone failed")
        self.assertEqual(failed.findings, [])
        self.assertEqual(succeeded.url, available)
        self.assertEqual(len(succeeded.findings), 1)

    def test_repeat_runs_keep_existing_checkouts(self):
        self.write_paper("https://github.com/owner/model")
        with patch("leak_agent.repository.discovery.clone_repository", self.clone_fixture):
            first = run_pipeline(self.paper, self.checkouts).repositories[0]
            second = run_pipeline(self.paper, self.checkouts).repositories[0]

        self.assertNotEqual(first.checkout_path.parent, second.checkout_path.parent)
        self.assertTrue(first.candidates[0].is_file())
        self.assertTrue(second.candidates[0].is_file())

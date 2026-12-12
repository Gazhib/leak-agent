import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from leak_agent.repository.discovery import discover_candidate_files, triage_repository
from leak_agent.repository.fetch import clone_repository


class CloneRepositoryTests(TestCase):
    @patch("leak_agent.repository.fetch.subprocess.run")
    def test_uses_repository_root_for_a_shallow_clone(self, run):
        destination = Path("paper-checkout").absolute()
        cases = (
            ("http://github.com/owner/model/tree/main", "https://github.com/owner/model"),
            ("https://gitlab.com/group/team/model.git/", "https://gitlab.com/group/team/model"),
        )
        for url, expected in cases:
            with self.subTest(url=url):
                self.assertEqual(clone_repository(url, destination), destination)
                self.assertEqual(run.call_args.args[0], [
                    "git", "clone", "--depth=1", "--no-tags", "--no-recurse-submodules",
                    "--", expected, str(destination),
                ])
                self.assertTrue(run.call_args.kwargs["check"])

    @patch("leak_agent.repository.fetch.subprocess.run")
    def test_rejects_non_repository_urls_before_starting_git(self, run):
        for url in ("file:///tmp/repo", "https://example.org/team/model",
                    "https://github.com/topics/training", "https://github.com/owner"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                clone_repository(url, "paper-checkout")
        run.assert_not_called()

    @patch("leak_agent.repository.fetch.subprocess.run")
    def test_reports_clone_failure(self, run):
        run.side_effect = subprocess.CalledProcessError(128, ["git", "clone"], stderr="Clone failed\n")
        with self.assertRaisesRegex(RuntimeError, "Clone failed"):
            clone_repository("https://github.com/owner/model", "paper-checkout")


class DiscoverCandidateFilesTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()

    def write(self, relative_path, source):
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")

    def test_finds_files_by_name_or_contents_and_filters_irrelevant_paths(self):
        self.write("src/train_model.py", "def run_epoch(): pass\n")
        self.write("datasets/loader.py", "def batches(): pass\n")
        self.write("experiment.py", "x_train, x_test = train_test_split(x)\n")
        self.write("main.py", "model.fit(x_train, y_train)\n")
        self.write("prepare.py", "scaler.fit_transform(x_train)\n")
        self.write("helpers.py", "def describe(): pass\n")
        for path in ("docs/train.py", "configs/data.py", "tests/preprocessing.py",
                     "assets/train.py", ".git/train.py", "test_training.py", "train.yaml"):
            self.write(path, "model.fit(x_train, y_train)\n")
        self.write("config_training.py", "EPOCHS = 20\n")

        self.assertEqual(discover_candidate_files(self.root), [
            self.root / "datasets/loader.py",
            self.root / "experiment.py",
            self.root / "main.py",
            self.root / "prepare.py",
            self.root / "src/train_model.py",
        ])

    def test_reads_only_notebook_code_cells(self):
        self.write("result.ipynb", json.dumps({"cells": [
            {"cell_type": "code", "source": ["loader = DataLoader(data)\n", "print(loader)"]},
        ]}))
        self.write("study.ipynb", json.dumps({"cells": [
            {"cell_type": "code", "source": "model.fit(inputs, targets)"},
        ]}))
        self.write("overview.ipynb", json.dumps({"cells": [
            {"cell_type": "markdown", "source": "Example: model.fit(x, y)"},
            {"cell_type": "code", "source": "print(message)", "outputs": ["model.fit(x, y)"]},
        ]}))
        self.write("train_broken.ipynb", "{invalid JSON")

        self.assertEqual(discover_candidate_files(self.root), [
            self.root / "result.ipynb", self.root / "study.ipynb",
        ])

    @patch("leak_agent.repository.fetch.subprocess.run")
    def test_triage_returns_paths_from_the_retained_checkout(self, run):
        destination = self.root / "checkout with spaces"

        def write_checkout(command, **kwargs):
            self.assertEqual(Path(command[-1]), destination)
            self.write("checkout with spaces/train.py", "model.fit(x_train, y_train)\n")

        run.side_effect = write_checkout
        candidates = triage_repository("https://github.com/owner/model", destination)

        self.assertEqual(candidates, [destination / "train.py"])
        self.assertEqual(candidates[0].read_text(encoding="utf-8"), "model.fit(x_train, y_train)\n")

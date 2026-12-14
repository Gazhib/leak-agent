from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from leak_agent import __main__ as cli


class ExpandPapersTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_directory_expands_to_sorted_pdfs_only(self):
        for name in ("b.pdf", "A.PDF", "notes.txt", "c.tex"):
            (self.root / name).touch()
        (self.root / "nested").mkdir()
        (self.root / "nested" / "d.pdf").touch()
        paper = self.root / "c.tex"

        papers = cli.expand_papers([self.root, paper])

        self.assertEqual(papers, [self.root / "A.PDF", self.root / "b.pdf", paper])

    def test_no_arguments_uses_default_directory(self):
        (self.root / "only.pdf").touch()
        with (
            patch.object(cli, "DEFAULT_PAPERS_DIRECTORY", self.root),
            patch.object(cli, "run_pipeline", side_effect=ValueError("stop")) as run,
            patch.object(cli, "write_report", return_value="not_verified"),
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()),
        ):
            cli.main(["--static-only", "--results-root", str(self.root / "results")])

        self.assertEqual(run.call_args.args[0], self.root / "only.pdf")

    def test_empty_directory_is_an_error(self):
        with self.assertRaises(SystemExit) as raised, redirect_stderr(StringIO()):
            cli.main([str(self.root), "--results-root", str(self.root / "results")])
        self.assertEqual(raised.exception.code, 2)

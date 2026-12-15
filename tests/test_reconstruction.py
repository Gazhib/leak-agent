import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from leak_agent.analysis.reconstruction import reconstruct_splits
from leak_agent.analysis.splits import SplitAudit
from leak_agent.pipeline import run_pipeline
from leak_agent.reporting import TargetExperiment, write_report


IMPORTS = "import pandas as pd\nfrom sklearn.model_selection import train_test_split\n"
LOAD = "df = pd.read_csv('pairs.csv')\n"
SPLIT = "train_df, test_df = train_test_split(df, test_size=2, shuffle=False)\n"
PREPARE = """df['product'] = df['reactions'].apply(lambda x: x.split('>')[-1])
df['reactants'] = df['reactions'].apply(lambda x: x.split('>')[0])
"""


class ReconstructionTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.data = self.root / "data" / "pairs.csv"
        self.data.parent.mkdir()
        self.data.write_text("id,reactions\n1,A>B\n2,C>D\n3,E>F\n4,A>B\n5,G>D\n", encoding="utf-8")

    def replay(self, code):
        source = self.root / "train.py"
        source.write_text(IMPORTS + code, encoding="utf-8")
        result = SplitAudit()
        reconstruct_splits(self.root, [source], result)
        return result

    def test_recovers_chained_seeded_splits_across_cells_without_executing_code(self):
        # With seed 42, the test rows are [1, 4], then validation is [2].
        self.data.write_text("id,reactions\n1,C>D\n2,C>D\n3,E>F\n4,A>B\n5,G>B\n", encoding="utf-8")
        cells = ["!pip install example", IMPORTS, LOAD, PREPARE, "raise_if_executed()",
                 "train_df, test_df = train_test_split(df, test_size=0.4, random_state=42)\n"
                 "train_df, val_df = train_test_split(train_df, test_size=1, random_state=42)"]
        notebook = self.root / "study.ipynb"
        notebook.write_text(json.dumps({"cells": [{"cell_type": "code", "source": c} for c in cells]}))
        audit = SplitAudit()
        reconstruct_splits(self.root, [notebook], audit)
        self.assertEqual(audit.reconstruction_skipped, {})
        self.assertEqual(len(audit.comparisons), 3)
        pair = next(c for c in audit.comparisons if c.splits == ("train", "test"))
        self.assertEqual(pair.records, (2, 2))
        self.assertEqual(pair.shared_distinct_records, 1)
        self.assertEqual(pair.shared_distinct_products, 2)
        self.assertEqual(pair.files[0], ["data/pairs.csv"])
        self.assertEqual(pair.reconstruction.source, "study.ipynb")
        self.assertEqual([(s.cell, s.line) for s in pair.reconstruction.steps], [(6, 1), (6, 2)])

    def test_whole_rows_are_used_by_default(self):
        (pair,) = self.replay(LOAD + SPLIT).comparisons
        self.assertEqual(pair.shared_distinct_records, 0)
        self.assertIsNone(pair.shared_distinct_products)
        self.data.write_text("value\na\nb\nc\na\nb\n")
        (pair,) = self.replay(LOAD + SPLIT).comparisons
        self.assertEqual(pair.shared_distinct_records, 2)

    def test_unsupported_or_ambiguous_plans_do_not_confirm_leakage(self):
        for code in (
            LOAD + "df = df.sort_values('id')\n" + SPLIT,
            LOAD + "df.dropna(inplace=True)\n" + SPLIT,
            LOAD + SPLIT + "train_df = train_df.sample(frac=0.5)\n",
            LOAD + SPLIT.replace("shuffle=False", "random_state=seed"),
            LOAD + SPLIT.replace("shuffle=False", "shuffle=True"),
            LOAD + SPLIT.replace("shuffle=False", "random_state=42, stratify=df['id']"),
            LOAD + SPLIT.replace("test_size=2", "test_size=9999"),
            LOAD.replace("pairs.csv", "../pairs.csv") + SPLIT,
            LOAD.replace("pairs.csv", "https://example.com/pairs.csv") + SPLIT,
            LOAD.replace("pairs.csv", "missing.csv") + SPLIT,
        ):
            with self.subTest(code=code):
                audit = self.replay(code)
                self.assertFalse(audit.comparisons)
                self.assertIn("train.py", audit.reconstruction_skipped)
        (self.root / "pairs.csv").write_text("value\na\nb\n")
        self.assertIn("ambiguous", self.replay(LOAD + SPLIT).reconstruction_skipped["train.py"])

    def test_budget_exhaustion_is_reported(self):
        with patch("leak_agent.analysis.reconstruction._MAX_BYTES", 1):
            audit = self.replay(LOAD + SPLIT)
        self.assertFalse(audit.comparisons)
        self.assertIn("budget", audit.reconstruction_skipped["train.py"])

    def test_static_pipeline_only_promotes_exact_record_matches(self):
        paper = self.root / "study.tex"
        paper.write_text(r"\url{https://github.com/example/repo}")

        def clone(url, destination):
            destination.mkdir()
            (destination / "train.py").write_text(IMPORTS + LOAD + PREPARE + SPLIT)
            (destination / "pairs.csv").write_bytes(self.data.read_bytes())
            return destination

        with patch("leak_agent.repository.discovery.clone_repository", clone):
            for exact, expected in [(True, "confirmed_leakage"), (False, "not_verified")]:
                if not exact:
                    self.data.write_text(self.data.read_text().replace("4,A>B", "4,Z>B"))
                result = run_pipeline(paper, self.root / "checkouts")
                report = self.root / "report.json"
                target = TargetExperiment("https://github.com/example/repo", entry_point="train.py")
                self.assertEqual(write_report(report, paper, result.repositories, model=None, error=None, target=target), expected)
                comparison = json.loads(report.read_text())["repositories"][0]["split_audit"]["comparisons"][0]
                self.assertEqual(comparison["shared_distinct_products"], 2)
                self.assertEqual(comparison["reconstruction"]["record_key"], "raw reaction")

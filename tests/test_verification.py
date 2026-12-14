import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from leak_agent.analysis.splits import SplitAudit
from leak_agent.repository.discovery import discover_candidate_files
from leak_agent.schemas import Assessment, Citation, InitialReview, Review
from leak_agent.verification.retrieval import ranked_excerpts
from leak_agent.verification.verifier import verify_repository


def response(review):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=review))])


def issue(verdict, excerpt=1):
    return Assessment(flag=None, verdict=verdict, category="tuning", severity="medium",
                      confidence=0.8, explanation="Check which partition is used.", paper_discrepancy=None,
                      citations=[Citation(excerpt=excerpt, line=1)])


class VerificationTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()

    def test_finds_late_split_and_tuning_code_with_original_coordinates(self):
        for i in range(8):
            (self.root / f"a_train_{i}.py").write_text("import pandas\n")
        (self.root / "z_train.ipynb").write_text(json.dumps({"cells": [
            *[{"cell_type": "code", "source": "!pip install example"} for _ in range(10)],
            {"cell_type": "code", "source": "train, test = train_test_split(df)"},
        ]}))
        (self.root / "z_search.py").write_text("\n" * 120 + "best_trial = result.get_best_trial(metric)\n")
        (self.root / "bench.sh").write_text("python train.py --train-split train0 --test-split val0")
        (self.root / "other.sh").write_text("echo unrelated")
        candidates = discover_candidate_files(self.root)
        self.assertNotIn(self.root / "other.sh", candidates)
        excerpts = ranked_excerpts(self.root, candidates, SplitAudit())
        self.assertEqual(len(excerpts), 3)
        by_file = {item.path.name: item for item in excerpts}
        self.assertEqual(by_file["z_train.ipynb"].cell, 11)
        search = by_file["z_search.py"]
        self.assertEqual(search.line + search.code.splitlines().index("best_trial = result.get_best_trial(metric)"), 121)
        self.assertIn("--test-split val0", by_file["bench.sh"].code)

    def test_repeated_logging_does_not_crowd_out_selection_and_final_metrics(self):
        for i in range(16):
            (self.root / f"model_{i}.py").write_text(f"run({i})\ntune.report(loss=val_loss)\n")
        (self.root / "train.py").write_text(
            "best = result.get_best_trial(metric)\n" + "\n" * 50 +
            "final_metrics = pipeline.evaluate(model, test_data)\n"
        )
        (self.root / "evaluate.py").write_text("result = mean(scores)\n")
        candidates = discover_candidate_files(self.root)
        excerpts = ranked_excerpts(self.root, candidates, SplitAudit())
        first_pass = "\n".join(item.code for item in excerpts[:12])
        for keyword in ("tune.report", "get_best_trial", "final_metrics", "mean(scores)"):
            self.assertIn(keyword, first_pass)

    def review(self, parse, ids, second=None, verdict="uncertain"):
        candidates = []
        for i in range(16):
            path = self.root / f"model{i}.py"
            path.write_text(f"train, test = train_test_split(dataset{i})")
            candidates.append(path)
        initial = InitialReview(assessments=[issue(verdict)], requested_excerpts=ids)
        parse.side_effect = [response(initial), response(second)]
        return verify_repository({}, self.root, candidates, [], "fixture")

    @patch("leak_agent.verification.verifier.OpenAI")
    def test_second_review_gets_only_requested_windows_and_validates_citations(self, client):
        parse = client.return_value.__enter__.return_value.chat.completions.parse
        second = Review(assessments=[issue("false_positive", 15)])
        audit = self.review(parse, [15, 15], second)
        self.assertEqual(parse.call_count, 2)
        first, final = [json.loads(c.kwargs["messages"][1]["content"]) for c in parse.call_args_list]
        self.assertEqual(len(first["excerpts"]), 12)
        self.assertEqual(set(first["available_excerpts"]), {"13", "14", "15", "16"})
        self.assertNotIn("available_excerpts", final)
        self.assertEqual(set(final["excerpts"]) - set(first["excerpts"]), {"15"})
        self.assertEqual(audit.additional_excerpts, [15])
        self.assertEqual(audit.assessments[0].verdict, "false_positive")
        self.assertEqual(audit.evidence[15].path, Path("model14.py"))

    @patch("leak_agent.verification.verifier.OpenAI")
    def test_invalid_request_or_bad_follow_up_preserves_initial_uncertainty(self, client):
        parse = client.return_value.__enter__.return_value.chat.completions.parse
        for ids, second, count in [([999], None, 1), ([14], None, 2), ([14], Review(assessments=[]), 2),
                                   ([14], Review(assessments=[issue("confirmed", 16)]), 2)]:
            parse.reset_mock()
            audit = self.review(parse, ids, second)
            self.assertEqual(parse.call_count, count)
            self.assertEqual(audit.assessments[0].verdict, "uncertain")
            self.assertTrue(audit.follow_up_error)
            self.assertEqual(len(audit.evidence), 12)

    @patch("leak_agent.verification.verifier.OpenAI")
    def test_definite_review_does_not_trigger_extra_call(self, client):
        parse = client.return_value.__enter__.return_value.chat.completions.parse
        audit = self.review(parse, [14], verdict="confirmed")
        self.assertEqual(parse.call_count, 1)
        self.assertEqual(audit.additional_excerpts, [])

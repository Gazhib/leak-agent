import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from leak_agent.pipeline import run_pipeline
from leak_agent.reporting import TargetExperiment, assess, write_report
from leak_agent.schemas import Assessment, Citation, Review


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

    def test_reports_saved_split_overlap_with_static_only_pipeline(self):
        self.write_paper("https://github.com/owner/model")

        def clone(url, checkout):
            data = checkout / "data"
            (data / "train").mkdir(parents=True)
            (data / "train" / "part.csv").write_text("id,value\n1,a\n1,a\n2,b\n", encoding="utf-8")
            (data / "test.csv").write_text("value,id\na,1\nc,3\n", encoding="utf-8")
            (data / "other_test.csv").write_text("id,value\n2,b\n", encoding="utf-8")
            return checkout

        with patch("leak_agent.repository.discovery.clone_repository", clone):
            repositories = run_pipeline(self.paper, self.checkouts).repositories

        (comparison,) = repositories[0].split_audit.comparisons
        self.assertEqual(comparison.files, (["data/train/part.csv"], ["data/test.csv"]))
        self.assertEqual(comparison.shared_distinct_records, 1)
        self.assertEqual(comparison.overlapping_rows, (2, 1))
        report = self.paper.with_suffix(".json")
        self.assertEqual(write_report(report, self.paper, repositories, model=None, error=None), "not_verified")
        target = TargetExperiment("https://github.com/owner/model", split_artifacts=["data/test.csv"])
        verdict = write_report(report, self.paper, repositories, model=None, error=None, target=target)
        self.assertEqual(verdict, "confirmed_leakage")

    def test_findings_outside_the_target_experiment_cannot_confirm_it(self):
        def repo(name, path, error=None):
            audit = {"evidence": {"1": {"path": path}}, "assessments": [
                {"verdict": "confirmed", "category": "test-set tuning", "citations": [{"excerpt": 1, "line": 1}]}]}
            return {"url": f"https://github.com/owner/{name}", "error": error, "audit": None if error else audit,
                    "split_audit": {"comparisons": []}}

        target = TargetExperiment("https://github.com/owner/model", entry_point="forecast.py")
        for repositories in ([repo("model", "", "checkout failed"), repo("baseline", "x.py")], [repo("model", "demo.py")]):
            result = assess(repositories, target, "fixture")
            self.assertEqual(result["final_verdict"], "not_verified")
            self.assertEqual([bool(item["out_of_scope"]) for item in result["findings"]], [True])
        target = TargetExperiment(target.repository, connected=["https://github.com/owner/model#demo.py"])
        self.assertEqual(assess(repositories, target, "fixture")["final_verdict"], "confirmed_leakage")

    def test_stage_four_rejects_bad_citations_and_continues(self):
        self.write_paper("https://github.com/owner/first", "https://github.com/owner/second")

        def respond(line):
            review = Review(assessments=[Assessment(
                flag=1, verdict="confirmed", category="scaling", severity="high", confidence=0.9,
                explanation="Scaling uses the full dataset.", paper_discrepancy=None,
                citations=[Citation(excerpt=1, line=line)],
            )])
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=review))])

        with (
            patch("leak_agent.repository.discovery.clone_repository", self.clone_fixture),
            patch("leak_agent.verification.verifier.OpenAI") as provider,
        ):
            parse = provider.return_value.__enter__.return_value.chat.completions.parse
            parse.side_effect = [respond(99), respond(1)]
            failed, verified = run_pipeline(self.paper, self.checkouts, audit_model="fixture").repositories

        self.assertEqual(parse.call_count, 2)
        self.assertIsNone(failed.audit)
        self.assertIn("outside the supplied evidence", failed.audit_error)
        self.assertEqual(len(failed.findings), 1)
        self.assertIsNone(verified.audit_error)
        self.assertEqual(verified.audit.evidence[1].path, Path("train.py"))

"""Save per-paper audit reports from the command line."""

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path

from .metrics import summarize
from .pipeline import RepositoryResult
from .schemas import AuditReport


@dataclass(frozen=True)
class TargetExperiment:
    """The published evaluation. `connected` lists "url" or "url#path" code shown to produce its score."""
    repository: str
    revision: str = ""
    entry_point: str = ""
    dataset_version: str = ""
    split_artifacts: list[str] = field(default_factory=list)
    connected: list[str] = field(default_factory=list)

    def anchors(self) -> set[tuple[str, str]]:
        own = [f"{self.repository}#{path}" for path in (self.entry_point, *self.split_artifacts) if path]
        return {(_key(url), path) for url, _, path in (entry.partition("#") for entry in own + self.connected)}


def _key(url: str) -> str:
    return url.lower().rstrip("/").removesuffix(".git")


def _findings(repo: dict, target: TargetExperiment | None) -> list[dict]:
    """List split-check and LLM findings with provenance and why each cannot confirm the target result."""
    audit, base = repo.get("audit") or {}, {"repository": repo["url"], "revision": repo.get("revision")}
    evidence = {str(key): str(item["path"]).replace("\\", "/") for key, item in (audit.get("evidence") or {}).items()}
    found = [{**base, "source": "split_check", "verdict": "confirmed", "split": "/".join(pair["splits"]),
              "mechanism": f"{pair['shared_distinct_records']} shared records", "paths": [
                  *pair["files"][0], *pair["files"][1], *filter(None, [(pair.get("reconstruction") or {}).get("source")])]}
             for pair in repo["split_audit"]["comparisons"] if pair["shared_distinct_records"]]
    found += [{**base, "source": "llm", "verdict": item["verdict"], "split": None, "mechanism": item["category"],
               "paths": sorted({evidence.get(str(cite["excerpt"])) for cite in item["citations"]} - {None})}
              for item in audit.get("assessments", [])]
    anchors = {path for url, path in target.anchors() if url == _key(repo["url"])} if target else set()
    stale = target and _key(repo["url"]) == _key(target.repository) and not (base["revision"] or "").startswith(
        target.revision)
    for item in found:
        item["out_of_scope"] = ("no target experiment declared" if not target else "target revision not checked out"
                                if stale else None if "" in anchors or anchors & set(item["paths"])
                                else "no evidence links this code to the published result")
    return found


def assess(repositories: list[dict], target: TargetExperiment | None, model: str | None) -> dict:
    """Return findings, target coverage, and a verdict that only in-scope findings can confirm."""
    findings = [item for repo in repositories for item in _findings(repo, target)]
    main = next((repo for repo in repositories if target and _key(repo["url"]) == _key(target.repository)), {})
    audit = main.get("audit") or {}
    reviewed = {str(item["path"]).replace("\\", "/") for item in (audit.get("evidence") or {}).values()}
    state = "not declared" if not target else "not linked" if not main else "failed" if main["error"] else "checked out"
    coverage = {"target_repository": state, "revision": main.get("revision") or "unknown",
                "dataset_version": getattr(target, "dataset_version", "") or "not declared",
                "entry_point": "reviewed" if target and target.entry_point in reviewed else "not reviewed",
                "split_comparisons": len(main.get("split_audit", {}).get("comparisons", [])),
                "llm_review": "failed" if main.get("audit_error") else "completed" if audit else "not run"}
    anchored = {url for url, _ in target.anchors()} if target else set()
    if any(item["verdict"] == "confirmed" and not item["out_of_scope"] for item in findings):
        verdict = "confirmed_leakage"
    elif not model or state != "checked out" or coverage["entry_point"] != "reviewed":
        verdict = "not_verified"
    elif any(item["verdict"] != "false_positive" and _key(item["repository"]) in anchored for item in findings) or any(
            repo.get("audit") is None for repo in repositories if _key(repo["url"]) in anchored):
        verdict = "inconclusive"
    else:
        verdict = "no_confirmed_leakage"
    return {"final_verdict": verdict, "target": target and asdict(target), "coverage": coverage, "findings": findings}


def _serialize(value: object) -> str | dict:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, AuditReport):
        return value.model_dump(mode="json")
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write_report(
    destination: Path, paper: Path, repositories: list[RepositoryResult],
    *, model: str | None, error: str | None, elapsed_seconds: float | None = None,
    target: TargetExperiment | None = None,
) -> str:
    """Write a JSON report and return its paper-level verdict."""
    records = json.loads(json.dumps([asdict(repository) for repository in repositories], default=_serialize))
    verdict = (scoped := assess(records, target, model))["final_verdict"]
    payload = {
        "paper": str(paper),
        "audit_model": model,
        "metrics": summarize([call for repo in repositories for call in repo.review_calls], elapsed_seconds),
        "final_verdict": verdict,
        **scoped,
        "error": error,
        "repositories": records,
    }
    temporary = destination.with_suffix(".tmp")
    try:
        temporary.write_text(json.dumps(payload, default=_serialize, indent=2) + "\n", encoding="utf-8")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return verdict

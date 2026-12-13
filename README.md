Paper-to-Repo Data Leakage Detection Agent

1. Core Idea

The goal of this project is to build an automated AI agent that audits academic machine learning papers alongside their linked GitHub repositories to detect data leakage.

Data leakage—such as applying feature scaling before a train/test split, overlapping samples across splits, or inadvertently including target information in features—frequently invalidates reported ML results. By combining deterministic code analysis with LLM-based reasoning, this agent will verify whether a paper's actual implementation matches its stated experimental methodology and flag potential leakage automatically.

2. Existing Landscape & The Research Gap

Several tools and repositories already tackle parts of the data leakage problem:

Static & Notebook Analyzers: LeakageDetector, NBLyzer, and AutoAudit.

Classifiers & Repositories: Snippet-level leakage classifiers, as well as open-source projects like DatLeak, leak-detect, and audit_leakage.

The Gap: Existing solutions primarily analyze isolated code snippets, single Jupyter notebooks, or standalone datasets in a vacuum. They lack the broader context of the academic paper itself—meaning they cannot check if the code contradicts the paper's claims (e.g., claiming a strict temporal split while implementing a random split). End-to-end paper-to-repo auditing remains an open gap.

3. Architecture: The Four-Stage Funnel

To keep the system fast, cost-effective, and reliable, the agent follows a four-stage funnel. Deterministic, plain code handles all fixed, mechanical tasks first, reserving the LLM strictly for high-level reasoning and cross-modal verification.

Stage 1: Paper Ingestion & URL Extraction (Deterministic Code)

Input: Academic paper (PDF or LaTeX/arXiv source).

Tasks:

Parse text and extract key sections (specifically Experiments, Methodology, Dataset, and Preprocessing).

Use regex and link parsers to extract linked GitHub (or GitLab) repository URLs.

Output: Structured paper summary + target repository URL(s).

Stage 2: Repository Triage & File Discovery (Deterministic Code)

Input: Target repository URL.

Tasks:

Clone or fetch the repository tree via API.

Scan directory structures and filter out irrelevant files (docs, configs, tests, assets).

Locate high-signal files: dataset loaders, preprocessing scripts, train/val/test split logic, and main training loops (.py and .ipynb).

Output: A pruned list of candidate source files relevant to data handling.

With Git installed, pass a Stage 1 repository URL to `triage_repository`.
It shallow-clones the default branch and returns paths in the retained checkout.

```python
from leak_agent.paper.parsing import parse_paper
from leak_agent.repository.discovery import triage_repository

paper = parse_paper("paper.pdf")
if paper["repository_urls"]:
    candidates = triage_repository(paper["repository_urls"][0], "paper-checkout")
```

Stage 3: Static Analysis & Heuristic Pre-Screening (Deterministic Code)

Input: Candidate source files from Stage 2.

Tasks:

Parse Python code using AST (Abstract Syntax Trees) or lightweight static analysis.

Flag common mechanical leakage patterns (e.g., calling fit_transform() before train_test_split(), global imputation/normalization, or data augmentation applied to the entire dataset).

Extract focused code blocks and call graphs around data splits and transformations to minimize noise.

Output: Targeted code snippets + preliminary static-analysis flags.

The analyzer flags fitting, imputation, normalization, and augmentation before
holdout or cross-validation splits. It follows simple aliases, branch joins,
and calls to helpers in the checkout. Findings contain snippets and locations
for the preprocessing and split, plus the call path when a helper is involved.
Notebook analysis follows saved cell order.

Run Stages 1–3 together with a local PDF or LaTeX file and a checkout directory.

```python
from leak_agent.pipeline import run_pipeline

result = run_pipeline("paper.pdf", "checkouts")
```

`result.paper` contains the extracted sections and repository links.
`result.repositories` contains each repository's checkout path, candidates, and
findings. Triage errors appear in the corresponding repository's `error` field.
Each run retains its checkouts in a separate directory.

Stage 4: Paper-to-Code Cross-Verification (LLM Reasoning)

Input: Relevant paper methodology excerpts (Stage 1) + targeted code snippets & static flags (Stage 3).

Tasks:

Verify Static Flags: Determine whether flagged patterns are genuine leakage or false positives.

Cross-Check Claims: Compare what the paper claims (e.g., "5-fold cross-validation with strict patient-level grouping") against what the code actually executes.

Detect Subtle Leakage: Identify semantic or domain-specific leakage that static rules miss.

Output: A structured audit report detailing detected leakage types, exact file/line references, discrepancies with the paper, and severity ratings.

Install with `python3 -m pip install -e .` in your Python environment. In PowerShell
use `python` in place of `python3`. Set `OPENAI_API_KEY` and `LEAK_AUDIT_MODEL`
in the environment or in a `.env` file in the directory where you run the command.

```sh
python3 -m leak_agent papers/first.pdf papers/second.pdf
```

Use `--static-only` to run Stages 1–3. `--checkout-root` changes the checkout
directory from its default of `checkouts`.

Each command creates a separate `results/audit-*/` folder with one JSON report per
paper. The terminal prints the report path. Each report includes `final_verdict`,
repository findings, citations, and any errors. Use `--results-root` to choose a
different results directory.

The final verdict is `confirmed_leakage` if any reviewed issue was confirmed,
`inconclusive` if verification was attempted but evidence was uncertain or a
repository lacked a review, or `no_confirmed_leakage` for completed reviews
without a confirmed or uncertain issue. A static-only run records `not_verified`.

```python
import os
from leak_agent.pipeline import run_pipeline

result = run_pipeline("paper.pdf", "checkouts", audit_model=os.environ["LEAK_AUDIT_MODEL"])
for repository in result.repositories:
    if repository.audit:
        print(repository.audit.model_dump_json(indent=2))
```

Stage 4 sends paper excerpts, up to eight static flags, and opening excerpts from up
to six candidate files to OpenAI. A report covers only those excerpts. Match each citation's
excerpt ID to `audit.evidence` for its repository-relative path and notebook cell.
Verification failures appear in `repository.audit_error`. With no source evidence,
Stage 4 skips the model call and leaves `repository.audit` empty.

4. Benchmarking & Evaluation

To validate the hybrid pipeline before running it at scale:

Component-Level Benchmarking: Use the labeled Python leakage dataset to test and tune the Stage 3 (static analysis) + Stage 4 (LLM) setup. Measure precision, recall, and false-positive reduction compared to using static analysis or an LLM alone.

End-to-End Validation: Curate a small test suite of real academic papers with known, documented leakage issues alongside verified "clean" papers to evaluate the full four-stage funnel.

5. Next Steps

[x] Define the Stage 4 audit report schema with leakage category, confidence, and evidence.

[ ] Build a prototype of Stages 1 & 2 (PDF parser + GitHub repo scanner).

[ ] Run baseline tests on the labeled Python leakage dataset to establish initial static-analysis heuristics.

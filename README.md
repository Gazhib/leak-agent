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

Locate dataset loaders, preprocessing scripts, train/val/test split logic and main training loops
in Python and notebooks. Shell launchers with split arguments are retained as text evidence.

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

Stage 3 also looks for saved splits such as `data/train.csv`, `data/test.csv`,
or files inside `data/train/` and `data/test/`. It compares exact records in
related CSV, TSV, and JSONL files, or exact entries in text manifests. The
`split_audit` output lists the files, counts for each partition, shared record
counts, and any files skipped within the 128 MiB per-repository read budget.

For a single CSV, Stage 3 also recognizes a top-level pandas `read_csv` with a
literal relative path followed by one or two scikit-learn `train_test_split` calls
on the dataframe. It can resolve a unique CSV basename in a subdirectory.
Reconstruction uses the installed scikit-learn on row indices with the supplied
literal parameters. Shuffled splits require an integer seed. The agent never
executes code from the checkout. Ambiguous or unsupported plans, such as stratified
splits, row sorting before the split, and subsampling afterward, appear in
`split_audit.reconstruction_skipped`. The separate reconstruction budget is 16
attempts, 500,000 rows per CSV and 128 MiB total per checkout.

Each reconstructed comparison records its source, cell and line numbers, parameters,
dataset path and comparison key. The default key is the complete CSV row. For code
that derives both product and reactants from a `reactions` column formatted as
`reactants>product`, the key is the exact raw reaction string. Product-only matches
are reported separately and do not trigger a positive verdict. These comparisons
do not perform chemical canonicalization. Results apply to the identified split
and the supplied CSV in its current order. Multiple notebooks can reuse a split,
so avoid adding duplicate counts across sources.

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
python3 -m leak_agent
```

With no arguments, the command audits every PDF directly inside `leak_agent/papers`,
in name order. You can also pass individual files or other directories. Each
directory contributes the PDFs directly inside it.

```sh
python3 -m leak_agent leak_agent/papers/2212.12478v1.pdf path/to/other-papers
```

Use `--static-only` to run Stages 1–3. `--checkout-root` changes the checkout
directory from its default of `checkouts`.

Each command creates a separate `results/audit-*/` folder with one JSON report per
paper. The terminal prints the report path. Each report includes `final_verdict`,
repository findings, citations, and any errors. Use `--results-root` to choose a
different results directory.

Each new CLI report includes a top-level `metrics` object for that paper.

| Field | Meaning |
| --- | --- |
| `elapsed_seconds` | Wall time from paper parsing through the last repository audit, excluding terminal output and report writing |
| `model_seconds` | Time spent in model calls, including SDK retries, already included in elapsed time |
| `model_calls` | Initial and follow-up calls across all repositories, counting each SDK call once |
| `input_tokens`, `output_tokens`, `total_tokens` | Token counts reported by the provider across those calls |
| `calls_without_usage` | Number of calls for which the provider returned no usage data |

Each repository's `review_calls` lists the phase, duration and token counts for
each call, including responses that failed citation validation. Cached input,
cache writes and reasoning tokens are included as separate details when available.
Do not add these details to `total_tokens` again.

Static-only runs and papers with no model calls show zero tokens. If
`calls_without_usage` is positive, the totals cover only calls with known usage.
If every call lacks usage, token totals are `null`. Existing reports are unchanged.

The final verdict applies to a declared `TargetExperiment` (repository, revision, entry point,
dataset version, split artifacts, and any other code shown to produce the published score).
Every split overlap and LLM assessment is listed in `findings` with its provenance, but only
findings whose evidence reaches the target code can make it `confirmed_leakage`. Otherwise the
verdict is `not_verified` when no target was declared, its checkout failed, its entry point was
not reviewed, or the run was static-only; `inconclusive` for unresolved issues in target code;
and `no_confirmed_leakage` otherwise. `coverage` records which artifacts and checks were available.

```python
import os
from leak_agent.pipeline import run_pipeline

result = run_pipeline("paper.pdf", "checkouts", audit_model=os.environ["LEAK_AUDIT_MODEL"])
for repository in result.repositories:
    if repository.audit:
        print(repository.audit.model_dump_json(indent=2))
```

Stage 4 ranks windows across candidate files and notebook cells by split creation,
preprocessing, tuning and evaluation signals. It sends OpenAI paper excerpts, up to
eight static flags, up to twelve ranked windows, summaries of split checks and
up to 24 additional window previews. Raw CSV records stay local. If a review has
an uncertain finding, the model can request up to four of those windows for one
additional review. Only IDs in the local list are accepted. If that review fails,
the initial assessment is preserved with `audit.follow_up_error`.
Match each citation's excerpt ID to `audit.evidence` for its repository-relative
path, starting line and notebook cell. `audit.additional_excerpts` lists the IDs
added by a successful second review.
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

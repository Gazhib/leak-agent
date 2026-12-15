# Audit bugs and fixes

## Baseline from `audit-08weq5ha`

The run produced 5 confirmed and 17 inconclusive verdicts across 22 papers. The [benchmark collection](../papers/README.md) labels a specific evaluation for 20 of those papers. Only 3 of the 10 known-leakage cases reached the LLM, and the audit reproduced none of their known leakage mechanisms. The static analyzer emitted zero findings. The deterministic split checker ran 34 comparisons across two papers, and only the unlabeled Retrosynthesis case had measured overlap.

## 1. Scope the final verdict to the published experiment

- [x] Require evidence that a finding applies to the named experiment before using it to confirm leakage. Record the repository or archive, revision or checksum, experiment entry point, dataset version, split, and mechanism. Use the same scope check for deterministic and LLM findings.
- [x] Track whether each required artifact and check was available. Preserve a finding from a cited baseline, demo, or related dataset with its own provenance. Allow it to affect the paper verdict when evidence connects that code path to the published result.

[Verdict aggregation](../leak_agent/reporting.py) currently accepts a confirmed finding from any extracted repository. In this run, ImageNetV2's primary checkout failed, and cited baseline code drove the paper verdict. ViEWS was confirmed from a demo notebook without evidence that it generated the published forecasts. Replaying those reports should surface the findings and mark the named evaluations as unverified.

## 2. Give the benchmark runner explicit experiment inputs

- [ ] Populate the [paper cases](../benchmarks/cases/papers.yaml) with the exact paper version, target evaluation, intended repo or replication archive, and a pinned revision or checksum. Record the entry point and split artifacts when available. Support local replication material and archived sources such as Dataverse.
- [ ] Implement the [benchmark evaluator](../benchmarks/evaluate.py). Store the expected mechanism and supporting reference for scoring, and keep those fields out of the LLM prompt. Run PDF link discovery independently so its accuracy can be measured on the same papers.

Twelve reports stopped at repository discovery. Six of those were known-leakage cases. The benchmark runner should be able to reach the intended Fitzpatrick17k and FAGCN repositories and identify the Dataverse packages for Kaufman, Muchlinski, and Wang. An unavailable artifact should produce a specific coverage result.

## 3. Fix PDF link extraction and checkout failures

- [ ] Normalize PDF text and use a layout-aware extraction fallback for missing spaces and wrapped URLs. Prefer complete hyperlink targets when available, deduplicate normalized URLs, and retain the page and surrounding text so cited repositories can be distinguished from project code.
- [ ] Use a Linux checkout environment for repositories with paths Windows cannot represent. Record the repository, revision, and cause when a checkout fails.

Regression cases for the [URL extractor](../leak_agent/paper/links.py) include the `ﬁ` ligature in Fitzpatrick17k, the missing space before CourtCast's URL, and truncated duplicate URLs in ImageNetV2. CIFAR-10.1's table lists relative paths for cited baselines under a shared GitHub host. If recognized, attribute them to the table and keep the study's own repository identity separate. The full ImageNetV2 checkout should succeed in the benchmark environment or appear as an explicit checkout failure.

## 4. Verify the leak at the right data unit

- [ ] Add cross-split checks for patient and lesion IDs, graph-node duplicates, and near-duplicate images. Use the dataset versions and partitions specified by each case. Report the comparison unit, split sizes, overlap counts, and similarity method or threshold where applicable.
- [ ] Trace whether imputation and other learned preprocessing fit on held-out rows before a split. Check suspected target proxies against feature definitions and when each value becomes available.
- [ ] Expand [source discovery](../leak_agent/repository/discovery.py) to cover required Lua and R paths. Surface unsupported formats and missing data explicitly. The [current saved-split checker](../leak_agent/analysis/splits.py) accepts CSV, TSV, JSONL, and TXT.

Start with the DermaMNIST lesion overlap, Squirrel and Chameleon duplicate nodes, DenseNet and Wide ResNet's original CIFAR evaluations, and the civil-war imputation cases. A check should reproduce the cited mechanism for the matching artifacts or explain which input or capability blocked verification. Preserve the Retrosynthesis regression case, which found 47 exact reactions and 64 distinct product strings shared across train and test in both reconstructed baselines.

## 5. Tighten LLM evidence and reporting

- [ ] Retrieve evidence for the target evaluation first, including the split construction and the path from training through checkpoint selection to the reported score. Require each assessment to cite the relevant source lines or deterministic measurements.
- [ ] Distinguish an observed code behavior, a condition verified in the inputs, and evidence that it affects the reported evaluation. MedMNIST used validation AUC for checkpoint selection even though the test set was scored each epoch. Retrosynthesis omitted an atom-map removal step in the shown code, but the checked CSV contained no atom-map syntax.
- [ ] Report code results, LLM assessments, and the combined verdict. Publish target-experiment coverage and known-mechanism recovery as separate benchmark metrics. Keep new findings visible, such as Wide ResNet's test-informed architecture choice, and give a reason for every skipped or inconclusive check.

The next benchmark report should let a reader tell whether the intended experiment ran, what each check measured, and why the final verdict applies to that experiment.

"""Select source windows around split, tuning and preprocessing operations."""

from pathlib import Path
import re

from ..analysis.evidence import Evidence
from ..analysis.source import read_source_units
from ..analysis.splits import SplitAudit


_SIGNALS = [
    (13, re.compile(r"\b(?:get_best_trial|tune\.report)\s*\(|\btest_split_f\b|"
                    r"--test[-_]split(?:-f\b|.*\bval\w*)|\b(?:val|validation)_data\s*=.*\btest_split\b")),
    (12, re.compile(r"\b(?:train_test_split|random_split|scaffold_split|group_split|"
                    r"\w*KFold|\w*ShuffleSplit|TimeSeriesSplit|cross_val_score|cross_validate)\s*\("
                    r"|\bfinal_metrics\s*=|\bmean\(\w*(?:scores|accs|metrics|accuracies|results)\)")),
    (11, re.compile(r"--(?:train|test|val|validation)[-_]split\b|\b(?:GridSearchCV|"
                    r"RandomizedSearchCV|tune\.run)\s*\(|\bbest_(?:params_|trial|score_)\b")),
    (10, re.compile(r"\b(?:train|test|val|validation)_split(?:_f)?\b|"
                    r"\b(?:drop_duplicates|duplicated|intersection|fit_transform|fit_resample)\s*\("
                    r"|\.apply\(canonicalize|\bdropna\(.*sort_values\(")),
    (8, re.compile(r"\b(?:sort_values|sample|dropna|canonicalize\w*|preprocess\w*|"
                   r"augment\w*|read_csv|read_parquet|load_dataset)\s*\(")),
    (6, re.compile(r"\b(?:val_data|train_data|test_data|val_df|test_df|train_df|"
                   r"validation_data|eval_dataset|test_dataset|best_model|early_stopping)\b")),
    (4, re.compile(r"\b(?:DataLoader|fit|transform|train|evaluate|predict|fillna)\s*\(")),
]


def preview(item: Evidence) -> str:
    """Show the strongest matching line so the verifier can select useful context."""
    lines = item.code.splitlines()
    for _, signal in _SIGNALS:
        for line in lines:
            if signal.search(line) and not line.lstrip().startswith("#"):
                return line.strip()[:220]
    return item.code[:220]


def _windows(path: Path, relative: Path, replayed: bool):
    for cell, code in read_source_units(path):
        lines = code.splitlines()
        anchors = []
        for index, line in enumerate(lines):
            text = line.strip()
            if not text or text.startswith(("#", "!", "%", "from ", "import ")):
                continue
            score = next((weight for weight, signal in _SIGNALS if signal.search(text)), 0)
            if score:
                anchors.append((score, index))
        covered = set()
        for score, index in sorted(anchors, key=lambda item: -item[0]):
            if index in covered:
                continue
            start = max(0, index - 8)
            while start < index and len("\n".join(lines[start:index])) > 700:
                start += 1
            snippet = "\n".join(lines[start:index+18])[:2000]
            covered.update(range(start, start + len(snippet.splitlines())))
            yield score + (2 if replayed else 0), Evidence(start + 1, cell, snippet, relative)


def ranked_excerpts(checkout: Path, candidates: list[Path], audit: SplitAudit) -> list[Evidence]:
    """Deduplicate repeated notebook code and reserve additional windows for follow-up."""
    replayed = {pair.reconstruction.source for pair in audit.comparisons if pair.reconstruction}
    ranked = []
    fallback = []
    for path in candidates:
        relative = path.relative_to(checkout)
        try:
            windows = list(_windows(path, relative, relative.as_posix() in replayed))
            if not windows and len(fallback) < 4:
                for cell, source in read_source_units(path):
                    if any(line.strip() and not line.strip().startswith(("#", "!", "%", "import ", "from "))
                           for line in source.splitlines()):
                        fallback.append(Evidence(1, cell, source[:1600], relative))
                        break
            ranked.extend(windows)
        except (OSError, ValueError, SyntaxError, RecursionError):
            continue
    if not ranked:
        return fallback

    seen = set()
    previews = set()
    selected, overflow = [], []
    per_file: dict[Path, int] = {}
    for _, excerpt in sorted(ranked, key=lambda item: -item[0]):
        fingerprint = tuple(line.strip() for line in excerpt.code.splitlines()
                            if line.strip() and not line.lstrip().startswith("#")
                            and (excerpt.path.suffix != ".sh" or "split" in line))
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        path = excerpt.path
        per_file[path] = per_file.get(path, 0) + 1
        anchor = preview(excerpt)
        # Identical split calls can have different preprocessing in adjacent lines.
        repeated_tuning = anchor in previews and ("tune.report(" in anchor or "get_best_trial(" in anchor)
        if per_file[path] > 6 or repeated_tuning:
            overflow.append(excerpt)
        else:
            selected.append(excerpt)
            previews.add(anchor)
        if len(selected) >= 36:
            break
    return (selected + overflow)[:36]

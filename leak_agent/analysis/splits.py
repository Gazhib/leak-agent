"""Compare saved split artifacts without executing repository code."""

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import re


_SPLITS = {
    "train": "train", "training": "train", "val": "validation", "valid": "validation",
    "validation": "validation", "dev": "validation", "test": "test", "testing": "test",
}
_SPLIT_TOKEN = re.compile(r"(?:^|[ ._-])(" + "|".join(_SPLITS) + r")(?=$|[ ._-]|\d+$)", re.I)
_FORMATS = {".csv", ".tsv", ".jsonl", ".txt"}
_METADATA = {"readme", "license", "requirements", "labels", "targets"}
_BYTE_BUDGET = 128 * 1024**2


@dataclass(frozen=True)
class SplitStep:
    cell: int | None
    line: int
    input: str
    outputs: tuple[str, str]
    options: dict[str, int | float | bool | None]


@dataclass(frozen=True)
class Reconstruction:
    source: str
    steps: list[SplitStep]
    record_key: str


@dataclass(frozen=True)
class SplitComparison:
    splits: tuple[str, str]
    files: tuple[list[str], list[str]]
    records: tuple[int, int]
    shared_distinct_records: int
    overlapping_rows: tuple[int, int]
    reconstruction: Reconstruction | None = None
    shared_distinct_products: int | None = None


@dataclass(frozen=True)
class SplitAudit:
    comparisons: list[SplitComparison] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)
    reconstruction_skipped: dict[str, str] = field(default_factory=dict)


def compare_records(
    splits: tuple[str, str], files: tuple[list[str], list[str]], a: Counter, b: Counter,
    *, reconstruction: Reconstruction | None = None, shared_distinct_products: int | None = None,
) -> SplitComparison:
    shared = a.keys() & b.keys()
    return SplitComparison(
        splits, files, (a.total(), b.total()), len(shared),
        (sum(a[key] for key in shared), sum(b[key] for key in shared)),
        reconstruction, shared_distinct_products,
    )


def _split_name(path: Path) -> tuple[Path, str] | None:
    for index, part in enumerate(path.parts[:-1]):
        if split := _SPLITS.get(part.lower()):
            parent = path.parts[:index] + path.parts[index + 1:-1]
            return Path(*parent), split
    matches = list(_SPLIT_TOKEN.finditer(path.stem))
    if len(matches) == 1:
        match = matches[0]
        stem = (path.stem[:match.start()] + path.stem[match.end():]).strip(" ._-")
        return path.parent / stem, _SPLITS[match[1].lower()]
    return None


def _record_key(record: object) -> bytes:
    return sha256(json.dumps(record, sort_keys=True).encode("utf-8")).digest()


def _read_records(path: Path) -> tuple[tuple[str, ...], Counter[bytes]]:
    suffix = path.suffix.lower()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if suffix in (".csv", ".tsv"):
            rows = csv.reader(stream, delimiter="," if suffix == ".csv" else "\t", strict=True)
            header = next(rows, [])
            if not header or len(set(header)) != len(header):
                raise ValueError("expected unique column names")
            order = sorted(range(len(header)), key=header.__getitem__)
            records: Counter[bytes] = Counter()
            for row in filter(None, rows):
                if len(row) != len(header):
                    raise ValueError("row does not match the header")
                records[_record_key([row[index] for index in order])] += 1
            return ("table", *(header[index] for index in order)), records

        lines = (line.strip() for line in stream if line.strip())
        if suffix == ".jsonl":
            return ("jsonl",), Counter(_record_key(json.loads(line)) for line in lines)
        return ("manifest",), Counter(_record_key(line) for line in lines)


def audit_saved_splits(root: Path) -> SplitAudit:
    """Find related saved splits and count exact shared records within each dataset."""
    groups: dict[Path, dict[str, list[Path]]] = defaultdict(lambda: defaultdict(list))
    for directory, folders, filenames in os.walk(root):
        folders[:] = [name for name in folders if not name.startswith(".") and name != "__pycache__"]
        for name in filenames:
            path = Path(directory, name)
            if name.startswith(".") or path.suffix.lower() not in _FORMATS or path.is_symlink():
                continue
            if identified := _split_name(path.relative_to(root)):
                group, split = identified
                if path.stem.lower() not in _METADATA and group.name.lower() not in _METADATA:
                    groups[group][split].append(path)

    result = SplitAudit()
    remaining = _BYTE_BUDGET
    for _, splits in sorted(groups.items()):
        if len(splits) < 2:
            continue
        records: dict[tuple[str, ...], dict[str, Counter[bytes]]] = defaultdict(lambda: defaultdict(Counter))
        files: dict[tuple[str, ...], dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for split, paths in sorted(splits.items()):
            for path in sorted(paths):
                relative = path.relative_to(root).as_posix()
                try:
                    size = path.stat().st_size
                    if size > remaining:
                        result.skipped[relative] = "saved-split read budget exceeded"
                        continue
                    remaining -= size
                    schema, counts = _read_records(path)
                except (OSError, ValueError, csv.Error, RecursionError) as error:
                    result.skipped[relative] = str(error)
                    continue
                records[schema][split].update(counts)
                files[schema][split].append(relative)

        for schema, partitions in records.items():
            available = (split for split in ("train", "validation", "test") if split in partitions)
            for left, right in combinations(available, 2):
                result.comparisons.append(compare_records(
                    (left, right), (files[schema][left], files[schema][right]),
                    partitions[left], partitions[right],
                ))
    return result

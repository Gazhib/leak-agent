"""Replay a narrow, deterministic subset of CSV splits without running checkout code."""

import ast
from collections import Counter
import csv
from itertools import combinations
import os
from pathlib import Path
import re

from .source import read_source_units
from .splits import Reconstruction, SplitAudit, SplitComparison, SplitStep, compare_records


_MAX_ROWS = 500_000
_MAX_BYTES = 128 * 1024**2
_MAX_REPLAYS = 16


def _step(statement: ast.Assign, cell: int | None) -> SplitStep:
    call = statement.value
    target = statement.targets[0]
    if not (
        isinstance(call, ast.Call) and len(call.args) == 1 and isinstance(call.args[0], ast.Name)
        and len(statement.targets) == 1 and isinstance(target, (ast.Tuple, ast.List))
        and len(target.elts) == 2 and all(isinstance(x, ast.Name) for x in target.elts)
    ):
        raise ValueError("expected a single dataframe and two named partitions")
    options = {}
    for keyword in call.keywords:
        if (
            keyword.arg not in {"test_size", "train_size", "random_state", "shuffle", "stratify"}
            or not isinstance(keyword.value, ast.Constant)
            or type(keyword.value.value) not in (int, float, bool, type(None))
            or keyword.arg in options
        ):
            raise ValueError("split parameters must be literal and unstratified")
        options[keyword.arg] = keyword.value.value
    if options.get("stratify") is not None:
        raise ValueError("stratified split unsupported")
    if options.get("shuffle", True) is not False and type(options.get("random_state")) is not int:
        raise ValueError("shuffled split requires an integer random_state")
    left, right = target.elts
    return SplitStep(cell, call.lineno, call.args[0].id, (left.id, right.id), options)


def _derived_column(statement: ast.stmt, frame: str, parts: set[str]) -> bool:
    """Allow row-wise derived columns and recognize raw reaction prediction pairs."""
    if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
        return False
    target, call = statement.targets[0], statement.value
    if not (
        isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id == frame
        and isinstance(target.slice, ast.Constant) and target.slice.value != "reactions"
        and isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "apply"
        and isinstance(call.func.value, ast.Subscript) and isinstance(call.func.value.value, ast.Name)
        and call.func.value.value.id == frame and isinstance(call.func.value.slice, ast.Constant)
        and len(call.args) == 1 and not call.keywords
    ):
        return False
    column, original = target.slice.value, call.func.value.slice.value
    if column in ("product", "reactants") and original != column:
        index = "-1" if column == "product" else "0"
        pattern = r"lambda (\w+): \1\.split\('>'\)\[" + index + r"\]"
        if original == "reactions" and re.fullmatch(pattern, ast.unparse(call.args[0])):
            parts.add(column)
        else:
            parts.discard(column)
    return True


def _check_partitions(statement: ast.stmt, steps: list[SplitStep]) -> None:
    outputs = {name for step in steps for name in step.outputs}
    for node in ast.walk(statement):
        if isinstance(node, ast.Name) and node.id in outputs and isinstance(node.ctx, (ast.Store, ast.Del)):
            raise ValueError("partition reassigned after splitting")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (isinstance(node.func.value, ast.Name) and node.func.value.id in outputs
                    and any(kw.arg == "inplace" for kw in node.keywords)):
                raise ValueError("partition modified in place")


def _plan(path: Path) -> tuple[str, list[SplitStep], bool] | None:
    units = list(read_source_units(path))
    if not all(any(token in code for _, code in units) for token in ("read_csv", "train_test_split")):
        return None

    frame = filename = None
    steps: list[SplitStep] = []
    parts = set()
    pandas_names, split_names = set(), set()
    for cell, code in units:
        try:
            statements = ast.parse(code).body
        except SyntaxError:
            if frame is None and "read_csv" not in code:
                continue  # notebook installation / magic cells
            raise ValueError("unparseable code after CSV load") from None
        for statement in statements:
            if isinstance(statement, ast.Import):
                pandas_names.update(a.asname or a.name for a in statement.names if a.name == "pandas")
            if isinstance(statement, ast.ImportFrom) and statement.module == "sklearn.model_selection":
                split_names.update(a.asname or a.name for a in statement.names if a.name == "train_test_split")
            assignment = isinstance(statement, ast.Assign)
            call = statement.value if assignment and isinstance(statement.value, ast.Call) else None
            if call and isinstance(call.func, ast.Attribute) and call.func.attr == "read_csv":
                if not (
                    frame is None and isinstance(call.func.value, ast.Name) and call.func.value.id in pandas_names
                    and len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Name)
                    and len(call.args) == 1 and isinstance(call.args[0], ast.Constant)
                    and isinstance(call.args[0].value, str) and not call.keywords
                ):
                    raise ValueError("expected one plain pandas CSV read with a literal path")
                frame, filename = statement.targets[0].id, call.args[0].value
                continue
            if frame is None:
                continue
            if call and isinstance(call.func, ast.Name) and call.func.id in split_names:
                step = _step(statement, cell)
                if len(steps) >= 2 or step.input != (steps[0].outputs[0] if steps else frame):
                    raise ValueError("expected a holdout followed by an optional training split")
                steps.append(step)
                continue
            if steps:
                _check_partitions(statement, steps)
                continue
            if _derived_column(statement, frame, parts):
                continue
            if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Name):
                continue
            if any(isinstance(n, ast.Name) and n.id == frame for n in ast.walk(statement)):
                raise ValueError("cannot verify CSV row order after preprocessing")
    if not steps:
        raise ValueError("no supported top-level scikit-learn split")
    return filename, steps, {"product", "reactants"} <= parts


def _dataset(root: Path, filename: str) -> Path:
    requested = Path(filename)
    if requested.anchor or ".." in requested.parts or requested.suffix.lower() != ".csv" or ":" in filename:
        raise ValueError("expected a checkout-relative CSV path")
    matches = []
    for directory, folders, files in os.walk(root):
        folders[:] = [f for f in folders if not f.startswith(".") and not Path(directory, f).is_symlink()]
        if requested.name in files:
            path = Path(directory, requested.name)
            if (len(requested.parts) == 1 or path.relative_to(root) == requested) and not path.is_symlink():
                if path.is_file() and path.resolve().is_relative_to(root.resolve()):
                    matches.append(path)
    if len(matches) != 1:
        raise ValueError("CSV missing or ambiguous in checkout")
    return matches[0]


def _partition(name: str) -> str:
    for word in re.split(r"[^a-z]+", name.lower()):
        if word in {"train", "training"}:
            return "train"
        if word in {"val", "valid", "validation", "dev"}:
            return "validation"
        if word in {"test", "testing"}:
            return "test"
    raise ValueError("unable to identify partition names")


def _replay(
    dataset: Path, root: Path, source: str, steps: list[SplitStep], reactions: bool,
) -> list[SplitComparison]:
    from sklearn.model_selection import train_test_split

    records = []
    with dataset.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        header = next(rows, [])
        if not header or len(set(header)) != len(header):
            raise ValueError("expected unique CSV column names")
        column = header.index("reactions") if reactions else None
        for row in rows:
            if not row:
                continue
            if len(row) != len(header) or len(records) >= _MAX_ROWS:
                raise ValueError("irregular CSV or reconstruction row limit exceeded")
            if reactions and row[column].count(">") != 1:
                raise ValueError("expected reactants>product pairs")
            records.append(row[column] if reactions else tuple(row))

    partitions = {}
    train = range(len(records))
    for step in steps:
        train, holdout = train_test_split(train, **step.options)
        name = _partition(step.outputs[1])
        if name == "train" or name in partitions:
            raise ValueError("ambiguous holdout partition")
        partitions[name] = holdout
    if _partition(steps[-1].outputs[0]) != "train":
        raise ValueError("ambiguous training partition")
    partitions["train"] = train
    counts = {key: Counter(records[i] for i in indices) for key, indices in partitions.items()}
    reconstruction = Reconstruction(source, steps, "raw reaction" if reactions else "CSV row")
    relative = dataset.relative_to(root).as_posix()
    result = []
    for left, right in combinations((s for s in ("train", "validation", "test") if s in partitions), 2):
        a, b = counts[left], counts[right]
        products = None
        if reactions:
            products = len({r.split(">")[1] for r in a} & {r.split(">")[1] for r in b})
        result.append(compare_records(
            (left, right), ([relative], [relative]), a, b,
            reconstruction=reconstruction, shared_distinct_products=products,
        ))
    return result


def reconstruct_splits(root: Path, candidates: list[Path], audit: SplitAudit) -> None:
    """Append source-attributed comparisons and report unsupported plans separately."""
    remaining, attempts = _MAX_BYTES, 0
    for path in candidates:
        if path.suffix.lower() not in (".py", ".ipynb"):
            continue
        source = path.relative_to(root).as_posix()
        try:
            plan = _plan(path)
            if plan is None:
                continue
            if attempts >= _MAX_REPLAYS:
                raise ValueError("reconstruction count limit reached")
            attempts += 1
            filename, steps, reactions = plan
            dataset = _dataset(root, filename)
            size = dataset.stat().st_size
            if size > remaining:
                raise ValueError("reconstruction read budget exceeded")
            remaining -= size
            audit.comparisons.extend(_replay(dataset, root, source, steps, reactions))
        except (OSError, ValueError, TypeError, SyntaxError, csv.Error, OverflowError, RecursionError) as error:
            audit.reconstruction_skipped[source] = str(error)

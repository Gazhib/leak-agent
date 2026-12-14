"""Read Python files and individual notebook code cells."""

from collections.abc import Iterator
import json
from pathlib import Path
import tokenize


def read_source_units(path: Path) -> Iterator[tuple[int | None, str]]:
    """Yield source text with its one-based notebook cell number, if any."""
    if path.suffix.lower() == ".py":
        with tokenize.open(path) as stream:
            yield None, stream.read()
        return
    if path.suffix.lower() == ".sh":
        yield None, path.read_text(encoding="utf-8-sig")
        return
    if path.suffix.lower() != ".ipynb":
        return

    with path.open(encoding="utf-8-sig") as stream:
        notebook = json.load(stream)
    cells = notebook.get("cells") if isinstance(notebook, dict) else None
    if not isinstance(cells, list):
        return
    for index, cell in enumerate(cells, start=1):
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        source = cell.get("source")
        if isinstance(source, str):
            yield index, source
        elif isinstance(source, list) and all(isinstance(line, str) for line in source):
            yield index, "".join(source)

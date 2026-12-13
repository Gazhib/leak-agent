"""Source locations and preliminary findings produced by static analysis."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Evidence:
    line: int
    cell: int | None
    code: str
    path: Path | None = None


@dataclass(frozen=True)
class Finding:
    path: Path
    rule: str
    transform: Evidence
    split: Evidence
    call_path: tuple[Evidence, ...] = ()

"""Find source files likely to contain data handling or model training code."""

import json
import os
from pathlib import Path
import re

from ..analysis.source import read_source_units
from .fetch import clone_repository


_IGNORED_DIRECTORIES = {
    "__pycache__", "assets", "build", "config", "configs", "dist", "doc", "docs",
    "documentation", "images", "node_modules", "site-packages", "test", "tests",
    "testing", "venv",
}
_IGNORED_STEMS = re.compile(
    r"^(?:conftest|setup|readme|license)$|^test_|_test$|^(?:config|configs|settings|conf)(?:_|$)"
)
_NAME_SIGNALS = {
    "augment", "augmentation", "data", "dataloader", "dataloaders", "datamodule",
    "dataset", "datasets", "evaluate", "evaluation", "loader", "loaders", "preprocess",
    "preprocessing", "split", "splits", "splitting", "train", "trainer", "training",
    "validate", "validation",
}
_CONTENT_SIGNAL = re.compile(
    r"\b(?:train_test_split|random_split)\b"
    r"|\b(?:train_split|test_split|val_split|get_best_trial|scaffold_split|GridSearchCV|RandomizedSearchCV)\b"
    r"|\btune\.(?:run|report)\s*\("
    r"|\b(?:(?:StratifiedGroup|Stratified|Group)?KFold|"
    r"(?:Stratified|Group)?ShuffleSplit|TimeSeriesSplit|group_split|cross_val_score|"
    r"cross_validate|DataLoader|TensorDataset|read_csv|read_parquet|load_dataset|"
    r"load_data|fit_transform|fit_resample|fillna|augment_data|augment_dataset|"
    r"StandardScaler|MinMaxScaler|RobustScaler|SimpleImputer|"
    r"train_step|training_step|train_model)\s*\("
    r"|\.\s*(?:fit|backward|train_on_batch)\s*\("
    r"|\bclass\s+\w+\s*\([^\n)]*\b(?:Dataset|IterableDataset|LightningDataModule)\b"
)


def discover_candidate_files(repository: str | Path) -> list[Path]:
    """Return Python, notebook and split configuration sources in repository path order."""
    root = Path(repository).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)

    candidates = []
    for directory, subdirectories, filenames in os.walk(root):
        subdirectories[:] = [
            name for name in subdirectories
            if not name.startswith(".") and name.lower() not in _IGNORED_DIRECTORIES
        ]
        for filename in filenames:
            path = Path(directory) / filename
            stem = path.stem.lower()
            if (
                filename.startswith(".")
                or path.suffix.lower() not in {".py", ".ipynb", ".sh"}
                or _IGNORED_STEMS.search(stem)
                or path.is_symlink()
                or not path.is_file()
            ):
                continue

            try:
                source = "\n".join(code for _, code in read_source_units(path))
            except (OSError, UnicodeError, SyntaxError, json.JSONDecodeError, RecursionError):
                continue
            if not source.strip() or "\0" in source:
                continue

            name_words = re.findall(r"[a-z0-9]+", stem)
            if path.suffix.lower() == ".sh":
                if re.search(r"--(?:train|test|val|validation)[-_]split\b", source):
                    candidates.append(path)
            elif _NAME_SIGNALS.intersection(name_words) or _CONTENT_SIGNAL.search(source):
                candidates.append(path)

    return sorted(candidates, key=lambda path: path.relative_to(root).as_posix())


def triage_repository(url: str, destination: str | Path) -> list[Path]:
    """Clone the repository and return candidate paths in the retained checkout."""
    return discover_candidate_files(clone_repository(url, destination))

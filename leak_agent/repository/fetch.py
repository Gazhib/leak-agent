"""Fetch repositories linked from papers."""

import os
from pathlib import Path
import subprocess

from ..paper.links import REPOSITORY_URL, extract_repo_urls


def clone_repository(url: str, destination: str | Path) -> Path:
    """Shallow-clone the default branch into a local directory and return its path."""
    url = url.strip().removesuffix("/")
    if not REPOSITORY_URL.fullmatch(url) or not (repositories := extract_repo_urls(url)):
        raise ValueError("Expected a GitHub or GitLab repository URL")

    https_url = "https://" + repositories[0].split("://", maxsplit=1)[1]
    destination = Path(destination).absolute()
    env = {
        **os.environ,
        "GIT_ALLOW_PROTOCOL": "https",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_LFS_SKIP_SMUDGE": "1",
    }
    try:
        subprocess.run(
            [
                "git", "clone", "--depth=1", "--no-tags", "--no-recurse-submodules",
                "--", https_url, str(destination),
            ],
            check=True,
            capture_output=True,
            text=True,
            errors="replace",
            env=env,
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(error.stderr.strip() or f"Could not clone {https_url}") from error
    return destination


def checkout_revision(checkout: Path) -> str | None:
    """Return the checked-out commit when the checkout is its own Git repository."""
    git = ["git", "-C", str(checkout), "rev-parse", "HEAD"]
    if (checkout / ".git").exists():
        return subprocess.run(git, capture_output=True, text=True).stdout.strip() or None

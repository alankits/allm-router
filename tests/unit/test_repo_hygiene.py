import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _git_check_ignore(path: str) -> int:
    """Exit code of `git check-ignore`: 0 ignored, 1 not ignored, 128 error.

    `--no-index` checks the patterns even for files that are already tracked.
    """
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "-q", path],
        cwd=REPO_ROOT,
        check=False,
    )
    return result.returncode


@pytest.mark.parametrize(
    "path",
    [".env", ".env.local", "router.db", "data/decisions.db", ".venv/bin/python"],
)
def test_secrets_and_local_data_are_ignored(path: str) -> None:
    assert _git_check_ignore(path) == 0, f"{path} could be committed"


@pytest.mark.parametrize("path", [".env.example", "config.example.yaml"])
def test_example_files_are_not_ignored(path: str) -> None:
    assert _git_check_ignore(path) == 1, f"{path} would be hidden from git"

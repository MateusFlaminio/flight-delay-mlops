"""infrastructure/vm1_tracking/scripts/fetch_joined_pointer.sh: copies VM1's committed
data/joined.dvc into the runner's checkout, so training pulls the live data."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "infrastructure/vm1_tracking/scripts/fetch_joined_pointer.sh"
POINTER = "outs:\n- md5: 0123abcd.dir\n  size: 4096\n  nfiles: 3\n  hash: md5\n  path: joined\n"

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None or shutil.which("bash") is None,
    reason="needs git and bash",
)


def git(repo, *args):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(repo), *args],
        check=True,
        capture_output=True,
    )


@pytest.fixture
def vm1_clone(tmp_path):
    """A stand-in for VM1's clone with data/joined.dvc committed by the ingest job."""
    repo = tmp_path / "vm1"
    (repo / "data").mkdir(parents=True)
    git(repo, "init", "-q")
    (repo / "data/joined.dvc").write_text(POINTER)
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "Add joined batches")
    return repo


def run(*args, env_dir=None, cwd):
    env = {k: v for k, v in os.environ.items() if k != "VM1_REPO_DIR"}
    if env_dir is not None:
        env["VM1_REPO_DIR"] = str(env_dir)
    return subprocess.run(
        ["bash", str(SCRIPT), *map(str, args)],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_copies_the_committed_pointer(vm1_clone, tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()

    result = run(env_dir=vm1_clone, cwd=checkout)

    assert result.returncode == 0, result.stderr
    assert (checkout / "data/joined.dvc").read_text() == POINTER
    assert "0123abcd.dir" in result.stdout
    assert "::warning::" not in result.stdout


def test_ignores_an_uncommitted_pointer(vm1_clone, tmp_path):
    # dvc add rewrites the file before dvc push; only a commit means "pushed to R2"
    (vm1_clone / "data/joined.dvc").write_text(POINTER.replace("0123abcd", "unpushed"))
    checkout = tmp_path / "checkout"
    checkout.mkdir()

    result = run(vm1_clone, checkout, cwd=tmp_path)

    assert result.returncode == 0, result.stderr
    assert (checkout / "data/joined.dvc").read_text() == POINTER


@pytest.mark.parametrize("case", ["unset", "not_a_repo", "subfolder", "no_pointer"])
def test_nothing_to_fetch_is_a_warning_not_an_error(case, tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    source = None
    if case == "not_a_repo":
        source = tmp_path / "plain"
        source.mkdir()
    elif case == "subfolder":
        # a wrong VM1_REPO_DIR inside some repository must not use that repository
        repo = tmp_path / "other"
        (repo / "sub").mkdir(parents=True)
        git(repo, "init", "-q")
        source = repo / "sub"
    elif case == "no_pointer":
        source = tmp_path / "empty_repo"
        source.mkdir()
        git(source, "init", "-q")
        (source / "README").write_text("x")
        git(source, "add", ".")
        git(source, "commit", "-qm", "init")

    result = run(env_dir=source, cwd=checkout)

    assert result.returncode == 0, result.stderr
    assert "::warning::No live data for training" in result.stdout
    assert not (checkout / "data/joined.dvc").exists()


def test_trusts_the_clone_of_another_user():
    # VM1's clone belongs to another user than the runner; git refuses it otherwise
    assert "safe.directory=$SRC" in SCRIPT.read_text()

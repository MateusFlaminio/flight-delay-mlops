"""Host scripts of the VM2 -> VM1 live-data pipeline (docs/dvc_live.md).

VM1's rsync deletes every file it copies from VM2's ready/ folder. A batch must
therefore only appear in ready/ once it is complete, or a pull at the wrong moment
takes (and deletes) a half-rotated file that ingest never reads.
"""

import re
import shutil
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VM2_SETUP = ROOT / "infrastructure/vm2_production/scripts/vm2_setup.sh"
VM1_SETUP = ROOT / "infrastructure/vm1_tracking/scripts/dvc_setup.sh"


def rotation_script(data_dir: Path, wait_seconds: int) -> str:
    """The rotate_inference.sh that vm2_setup.sh writes, for `data_dir`."""
    text = VM2_SETUP.read_text()
    body = re.search(r"<<'ROT'\n(.*?)\nROT\n", text, re.DOTALL).group(1)
    assert "sleep 5" in body
    return body.replace("__DATA_DIR__", str(data_dir)).replace(
        "sleep 5", f"sleep {wait_seconds}"
    )


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_ready_only_ever_holds_complete_batches(tmp_path):
    data = tmp_path / "inference"
    data.mkdir()
    (data / "active.jsonl").write_text('{"request_id": "a"}\n')
    (data / "active_labels.jsonl").write_text('{"request_id": "a"}\n')
    script = tmp_path / "rotate.sh"
    script.write_text(rotation_script(data, wait_seconds=2))

    rotation = subprocess.Popen(["bash", str(script)])
    time.sleep(0.8)  # inside the wait for in-flight writes: what a pull would see
    during = sorted(p.name for p in (data / "ready").iterdir())
    rotating = sorted(p.name for p in (data / "rotating").iterdir())
    assert rotation.wait(timeout=10) == 0

    assert during == []  # nothing an rsync could take half-written
    assert len(rotating) == 2
    after = sorted(p.name for p in (data / "ready").iterdir())
    assert [name.split("_")[0] for name in after] == ["batch", "labels"]
    assert all(name.endswith(".jsonl") for name in after)
    assert list((data / "rotating").iterdir()) == []
    assert not (data / "active.jsonl").exists()


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_nothing_to_rotate_creates_no_files(tmp_path):
    data = tmp_path / "inference"
    data.mkdir()
    script = tmp_path / "rotate.sh"
    script.write_text(rotation_script(data, wait_seconds=0))

    subprocess.run(["bash", str(script)], check=True)

    assert list((data / "ready").iterdir()) == []


def test_vm1_pull_takes_only_complete_jsonl_files():
    # defence in depth: an older rotation script left *.jsonl.tmp files in ready/
    pull = next(
        line for line in VM1_SETUP.read_text().splitlines() if "PULL_CMD=" in line
    )
    assert "--remove-source-files" in pull
    assert "--include='*.jsonl' --exclude='*'" in pull


# --- Where the API writes its batch logs (INFERENCE_DATA_DIR) ---------------------

VM2_COMPOSE = ROOT / "infrastructure/vm2_production/docker-compose.yml"
CD_WORKFLOW = ROOT / ".github/workflows/4_continuous_deployment.yml"
INFERENCE_CHECK = "Check the inference log folder"


def deploy_steps() -> list[dict]:
    import yaml

    (job,) = yaml.safe_load(CD_WORKFLOW.read_text())["jobs"].values()
    return job["steps"]


def test_api_batch_logs_go_to_the_folder_the_rotation_cron_watches():
    import yaml

    api = yaml.safe_load(VM2_COMPOSE.read_text())["services"]["serving-api"]
    (mount,) = [v for v in api["volumes"] if v.endswith(":/app/data/inference")]
    # configurable (workflow 4 passes an absolute path), and the default is the
    # folder vm2_setup.sh creates and its rotation script watches
    assert mount.startswith("${INFERENCE_DATA_DIR:-../../serving/data/inference}")
    assert 'DATA_DIR="${DATA_DIR:-$REPO_ROOT/serving/data/inference}"' in (
        VM2_SETUP.read_text()
    )


def test_deploy_passes_an_absolute_inference_folder_and_checks_it_first():
    import yaml

    workflow = yaml.safe_load(CD_WORKFLOW.read_text())
    assert workflow["env"]["INFERENCE_DATA_DIR"] == "${{ vars.INFERENCE_DATA_DIR }}"
    names = [step["name"] for step in deploy_steps()]
    assert names.index(INFERENCE_CHECK) < names.index(
        "Pull and Deploy Production Stack"
    )


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize(
    ("value", "ok", "message"),
    [
        ("", False, "absolute folder"),
        ("../../data/inference", False, "absolute folder"),
        ("{workspace}/data/inference", False, "inside the runner's checkout"),
        ("{tmp}/missing", False, "does not exist"),
        ("{tmp}/inference", True, "API batch logs ->"),
    ],
)
def test_deploy_refuses_a_folder_the_pipeline_would_lose(tmp_path, value, ok, message):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (tmp_path / "inference/ready").mkdir(parents=True)
    script = next(s["run"] for s in deploy_steps() if s["name"] == INFERENCE_CHECK)
    env = {
        "PATH": "/usr/bin:/bin",
        "GITHUB_WORKSPACE": str(workspace),
        "INFERENCE_DATA_DIR": value.format(workspace=workspace, tmp=tmp_path),
    }

    result = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert (result.returncode == 0) is ok, result.stdout
    assert message in result.stdout

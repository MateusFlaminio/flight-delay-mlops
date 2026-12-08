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

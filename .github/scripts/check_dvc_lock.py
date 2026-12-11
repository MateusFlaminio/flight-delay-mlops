"""Fail if dvc.lock doesn't match the code and params of the DVC stages.

VM1 never runs `dvc repro` (no disk or RAM for it): it pulls the stage outputs that
dvc.lock points to. So whoever changes a stage's code, command or params must rebuild
it on their own machine and commit the new dvc.lock:

    uv run dvc repro && uv run dvc push && git add dvc.lock

Runs in CI without any data: missing data ("deleted", "not in cache") is ignored, only
changes to git-tracked files, params and commands count.
"""

import json
import subprocess
import sys

DATA_ONLY = {"deleted", "not in cache"}


def stale_reasons(status):
    reasons = []
    for stage, changes in status.items():
        if stage.endswith(".dvc"):  # data pointers like data/joined.dvc, not stages
            continue
        for change in changes:
            if not isinstance(change, dict):  # e.g. "changed command", "always changed"
                reasons.append(f"{stage}: {change}")
                continue
            for path, state in change.get("changed deps", {}).items():
                if isinstance(state, dict):  # params: {"features.x": "modified"}
                    for param, param_state in state.items():
                        reasons.append(f"{stage}: param {param} {param_state}")
                elif state not in DATA_ONLY:
                    reasons.append(f"{stage}: {path} {state}")
    return reasons


def main():
    result = subprocess.run(
        ["dvc", "status", "--json"], capture_output=True, text=True, check=True
    )
    reasons = stale_reasons(json.loads(result.stdout or "{}"))
    if not reasons:
        print("dvc.lock matches the code and params of every stage")
        return
    for reason in reasons:
        print(f"::error::dvc.lock is stale: {reason}")
    sys.exit(
        "Rebuild on your machine and commit the lock file: "
        "uv run dvc repro && uv run dvc push && git add dvc.lock"
    )


if __name__ == "__main__":
    main()

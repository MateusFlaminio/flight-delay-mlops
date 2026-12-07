"""Contracts between the continuous-training workflow, the deploy workflow and VM2.

These are static checks of the YAML: the workflows only run on the self-hosted
runners, so a regression here would otherwise only show up in production.
"""

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github/workflows"
CT_WORKFLOW = WORKFLOWS / "5_continuous_training.yml"
CD_WORKFLOW = WORKFLOWS / "4_continuous_deployment.yml"
VM2_COMPOSE = ROOT / "infrastructure/vm2_production/docker-compose.yml"


def load(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def triggers(workflow: dict) -> dict:
    # PyYAML (YAML 1.1) parses the `on` key as the boolean True
    return workflow.get("on") or workflow[True]


def steps(workflow: dict) -> dict[str, dict]:
    (job,) = workflow["jobs"].values()
    return {step["name"]: step for step in job["steps"]}


@pytest.fixture(scope="module")
def ct() -> dict:
    return load(CT_WORKFLOW)


def test_ct_is_started_by_workflow_dispatch_with_a_reason(ct):
    # The alert webhook dispatches it on main with a `reason` input.
    # repository_dispatch always runs on the default branch (dev), which never promotes.
    on = triggers(ct)
    assert set(on) == {"workflow_dispatch"}
    assert "reason" in on["workflow_dispatch"]["inputs"]


def test_ct_steps_run_with_pipefail(ct):
    # Without an explicit `shell: bash`, GitHub uses `bash -e` (no pipefail), and
    # `docker run ... | tee train.log` would hide a failed training run
    default_shell = (ct.get("defaults") or {}).get("run", {}).get("shell")
    for name, step in steps(ct).items():
        if "run" in step:
            assert step.get("shell", default_shell) == "bash", name


def test_ct_fails_when_training_reports_no_version(ct):
    script = steps(ct)["Retrain in container and mark as staging"]["run"]
    assert "| tee train.log" in script
    assert 'if [ -z "$staged" ]' in script
    assert "exit 1" in script


def test_ct_compares_and_promotes_the_version_it_trained(ct):
    # Never through the @staging alias, which workflow 2 on dev may have moved
    by_name = steps(ct)
    compare = by_name["Compare the new version with @production"]["run"]
    promote = by_name["Promote the new version to production"]
    assert '--challenger-version "${STAGED_VERSION}"' in compare
    assert '-m src.models.registry "${STAGED_VERSION}"' in promote["run"]
    assert "--from-alias" not in compare + promote["run"]
    assert "env.SOURCE_BRANCH == 'main'" in promote["if"]


def test_ct_runs_the_comparison_and_caps_memory(ct):
    # compare.py exists now: no "is it there?" guard, and both containers are capped
    # so a heavy run is killed instead of MLflow/Postgres on VM1 (4 GB)
    by_name = steps(ct)
    assert "Check that the comparison step exists" not in by_name
    assert (ROOT / "src/models/compare.py").is_file()
    for name in (
        "Retrain in container and mark as staging",
        "Compare the new version with @production",
    ):
        assert "--memory=3g" in by_name[name]["run"], name
    (job,) = ct["jobs"].values()
    assert job["timeout-minutes"] > 0


def test_cd_passes_the_dispatch_token_to_the_alert_webhook():
    # Compose runs from the runner's checkout, where VM2's .env does not exist; the
    # token must come from the workflow or every deploy turns the trigger off
    cd = load(CD_WORKFLOW)
    assert cd["env"]["RETRAIN_DISPATCH_TOKEN"] == (
        "${{ secrets.RETRAIN_DISPATCH_TOKEN }}"
    )
    deploy = steps(cd)["Pull and Deploy Production Stack"]["run"]
    assert "alert-webhook-logger" in deploy

    service = load(VM2_COMPOSE)["services"]["alert-webhook-logger"]
    env = dict(item.split("=", 1) for item in service["environment"])
    assert env["RETRAIN_DISPATCH_TOKEN"] == "${RETRAIN_DISPATCH_TOKEN:-}"
    # Set by the runner in workflow 4 (owner/repo)
    assert env["GITHUB_REPOSITORY"] == "${GITHUB_REPOSITORY:-}"

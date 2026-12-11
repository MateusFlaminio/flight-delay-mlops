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


def test_ct_smoke_tests_the_new_version_before_promoting(ct):
    # The comparison scores the model with sklearn directly; only the serving image
    # shows serving-only failures (e.g. a signature the API's requests don't match)
    (job,) = ct["jobs"].values()
    order = [step["name"] for step in job["steps"]]
    smoke_name = "Smoke-test the new version in the serving image"
    smoke = steps(ct)[smoke_name]
    promote = steps(ct)["Promote the new version to production"]

    assert (
        order.index("Compare the new version with @production")
        < order.index(smoke_name)
        < order.index("Promote the new version to production")
    )
    assert "steps.compare.outputs.promote == 'true'" in smoke["if"]
    assert "steps.smoke.outcome == 'success'" in promote["if"]

    script = smoke["run"]
    # the image workflow 4 deploys, with the version this run trained
    assert '"${IMAGE_REPOSITORY}:${SOURCE_SHA}"' in script
    assert smoke["env"]["MODEL_ALIAS"] == "staging"
    assert '"model_version\\":\\"${STAGED_VERSION}\\"' in script
    # same patience as workflow 4's health check, sandbox so monitoring ignores it
    assert "--retry 20" in script
    assert '"mode":"sandbox"' in script
    assert '"mode":"live"' not in script


def test_ct_always_removes_the_smoke_test_container(ct):
    cleanup = steps(ct)["Remove the smoke-test container"]
    assert cleanup["if"] == "always()"
    assert "docker rm -f ct-serving-app" in cleanup["run"]


def smoke_test_payload(ct) -> dict:
    """The JSON body the smoke test posts to /classify, as the API receives it."""
    import json
    import re

    script = steps(ct)["Smoke-test the new version in the serving image"]["run"]
    body = re.search(r"-d '(\{.*?\})'\)", script, re.DOTALL).group(1)
    return json.loads(re.sub(r"\$\{\{[^}]*\}\}", "0", body))


def test_ct_smoke_test_payload_is_a_valid_api_request(ct):
    from serving.schemas import BatchInferenceRequest

    request = BatchInferenceRequest(**smoke_test_payload(ct))
    assert request.mode == "sandbox"
    assert len(request.instances) == 2


DELIVERY_WORKFLOW = WORKFLOWS / "2_continuous_delivery.yml"
FETCH_STEP = "Fetch the live-data pointer from VM1's clone"


@pytest.mark.parametrize(
    ("path", "training_step"),
    [
        (DELIVERY_WORKFLOW, "Train Model in container and Mark as Staging"),
        (CT_WORKFLOW, "Retrain in container and mark as staging"),
    ],
)
def test_training_workflows_fetch_the_live_data_pointer_first(path, training_step):
    # Both train on the same data: workflow 3 promotes workflow 2's model with no
    # comparison, so without it a dev -> main merge would drop the live data
    workflow = load(path)
    (job,) = workflow["jobs"].values()
    order = [step["name"] for step in job["steps"]]
    assert order.index(FETCH_STEP) < order.index(training_step)
    fetch = steps(workflow)[FETCH_STEP]["run"]
    assert "infrastructure/vm1_tracking/scripts/fetch_joined_pointer.sh" in fetch
    assert workflow["env"]["VM1_REPO_DIR"] == "${{ vars.VM1_REPO_DIR }}"
    assert (
        ROOT / "infrastructure/vm1_tracking/scripts/fetch_joined_pointer.sh"
    ).is_file()


def test_training_container_pulls_the_live_data_strictly():
    # A pointer whose data isn't on R2 must fail the run, not train without live data
    lines = (ROOT / "training/entrypoint.sh").read_text().splitlines()
    strict = next(i for i, line in enumerate(lines) if "dvc pull data/joined" in line)
    assert "--allow-missing" not in lines[strict]
    assert any("-f data/joined.dvc" in line for line in lines[:strict])


def test_training_container_pulls_only_what_training_reads():
    # VM1 has ~3 GB of free disk and a 3 GB container: no full pull, no `dvc repro`
    # (build_features alone needs ~9 GB of RAM), only the data train.py reads
    commands = [
        line.strip()
        for line in (ROOT / "training/entrypoint.sh").read_text().splitlines()
        if line.strip().startswith("dvc ")
    ]
    pulls = [c for c in commands if c.startswith("dvc pull")]
    assert pulls == [
        "dvc pull data/processed/flights_clean.parquet",
        "dvc pull data/joined",
    ]
    assert not any(c.startswith("dvc repro") for c in commands)
    train = (ROOT / "src/models/train.py").read_text()
    assert 'DATA_PATH = ROOT / "data/processed/flights_clean.parquet"' in train


def test_ci_fails_a_stale_dvc_lock():
    ci = yaml.safe_load(
        (ROOT / ".github/workflows/1_continuous_integration.yml").read_text()
    )
    runs = [step.get("run", "") for step in ci["jobs"]["lint"]["steps"]]
    assert any(".github/scripts/check_dvc_lock.py" in run for run in runs)


def test_vm_workflows_prune_old_images():
    # Every run pulls images tagged with a new SHA; without pruning they fill the disk
    for name in (
        "2_continuous_delivery",
        "3_continuous_staging",
        "4_continuous_deployment",
        "5_continuous_training",
    ):
        workflow = yaml.safe_load((ROOT / f".github/workflows/{name}.yml").read_text())
        last = next(iter(workflow["jobs"].values()))["steps"][-1]
        assert last["if"] == "always()"
        assert "docker image prune" in last["run"]


def test_ct_summary_reports_the_live_rows(ct):
    by_name = steps(ct)
    train = by_name["Retrain in container and mark as staging"]["run"]
    assert "live rows in the registered model" in train
    assert "LIVE_ROWS=" in train
    assert "Live rows used" in by_name["Job summary"]["run"]


def test_no_workflow_sends_live_traffic():
    # A test request in mode "live" enters drift / performance monitoring and the
    # live data VM1 ingests (and training uses); every check must be sandbox
    for path in sorted(WORKFLOWS.glob("*.yml")):
        assert '"mode":"live"' not in path.read_text().replace(" ", ""), path.name
        for job in load(path)["jobs"].values():
            for step in job["steps"]:
                run = step.get("run", "")
                if "curl" in run and "/classify" in run:
                    assert '"mode":"sandbox"' in run, (path.name, step["name"])

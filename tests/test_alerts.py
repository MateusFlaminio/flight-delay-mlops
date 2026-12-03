"""Contract tests for the Prometheus alert rules and Alertmanager config (VM2).

The behaviour of each rule (fires above its threshold, silent below) is tested by
promtool in infrastructure/vm2_production/prometheus/tests/alerts_test.yml. These
tests run without Prometheus and guard the parts promtool can't see: every metric
an alert reads must actually be produced, and every rule must be routable.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from prometheus_client import REGISTRY

import serving.app  # noqa: F401  (registers the serving metrics)
from tests.test_exporter import registry_for, write_drift, write_round

VM2_DIR = Path(__file__).resolve().parents[1] / "infrastructure/vm2_production"
PROMETHEUS_DIR = VM2_DIR / "prometheus"
SEVERITIES = {"critical", "warning"}
COMPONENTS = {"serving", "drift", "performance", "monitoring"}
ANNOTATIONS = {"summary", "description", "action"}
# Produced by Prometheus itself or prometheus_fastapi_instrumentator
EXTERNAL_METRICS = {"up", "http_requests_total"}


def load_rules(name: str) -> list[dict]:
    data = yaml.safe_load((PROMETHEUS_DIR / name).read_text(encoding="utf-8"))
    return [rule for group in data["groups"] for rule in group["rules"]]


ALERTS = load_rules("alerts.yml")


def produced_metrics(tmp_path) -> set[str]:
    write_drift(tmp_path)
    write_round(tmp_path, "1", 0.6)
    names = {family.name for family in registry_for(tmp_path).collect()}
    for family in REGISTRY.collect():
        names.add(family.name)
        if family.type == "counter":
            names.add(f"{family.name}_total")
    names |= {rule["record"] for rule in load_rules("rules.yml") if "record" in rule}
    return names


def test_alert_rules_are_labelled_and_documented():
    assert ALERTS, "alerts.yml defines no rules"
    names = [rule["alert"] for rule in ALERTS]
    assert len(names) == len(set(names)), "duplicate alert names"
    for rule in ALERTS:
        assert rule["labels"]["severity"] in SEVERITIES, rule["alert"]
        assert rule["labels"]["component"] in COMPONENTS, rule["alert"]
        assert ANNOTATIONS <= set(rule["annotations"]), rule["alert"]


def test_alert_metrics_are_produced(tmp_path):
    """A renamed exporter/serving metric must not silently disable an alert."""
    produced = produced_metrics(tmp_path)
    for rule in ALERTS:
        used = set(
            re.findall(r"\b(flight_[a-z_:0-9]+|up|http_requests_total)\b", rule["expr"])
        )
        missing = used - produced - EXTERNAL_METRICS
        assert not missing, f"{rule['alert']} reads unknown metrics {sorted(missing)}"


def test_every_alert_has_a_promtool_test():
    tests = yaml.safe_load(
        (PROMETHEUS_DIR / "tests/alerts_test.yml").read_text(encoding="utf-8")
    )
    tested = {
        case["alertname"]
        for group in tests["tests"]
        for case in group.get("alert_rule_test", [])
        if case.get("exp_alerts")
    }
    assert {rule["alert"] for rule in ALERTS} <= tested


def test_alertmanager_routes_every_severity_and_inhibits_known_alerts():
    config = yaml.safe_load(
        (VM2_DIR / "alertmanager/alertmanager.yml").read_text(encoding="utf-8")
    )
    receivers = {receiver["name"] for receiver in config["receivers"]}
    routes = config["route"]["routes"]
    assert config["route"]["receiver"] in receivers
    assert {route["receiver"] for route in routes} <= receivers
    routed = {m for route in routes for m in route["matchers"]}
    assert {f'severity="{severity}"' for severity in SEVERITIES} <= routed

    names = {rule["alert"] for rule in ALERTS}
    for rule in config["inhibit_rules"]:
        for matcher in rule["source_matchers"] + rule["target_matchers"]:
            for alert in re.search(r'alertname=~?"([^"]+)"', matcher)[1].split("|"):
                assert alert in names, f"inhibit rule names unknown alert {alert}"


@pytest.mark.skipif(shutil.which("promtool") is None, reason="promtool not installed")
def test_promtool_rules():
    for args in (
        ["check", "rules", "rules.yml", "alerts.yml"],
        ["test", "rules", "tests/alerts_test.yml"],
    ):
        result = subprocess.run(
            ["promtool", *args],
            cwd=PROMETHEUS_DIR,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr

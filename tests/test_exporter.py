"""Tests for the monitoring Prometheus exporter (src/monitoring/exporter.py)."""

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from prometheus_client import CollectorRegistry

from src.monitoring.drift_detection import write_drift_output
from src.monitoring.evaluation import write_round_metrics
from src.monitoring.exporter import MonitoringCollector

DASHBOARD_DIR = (
    Path(__file__).resolve().parents[1]
    / "infrastructure/vm2_production/grafana/provisioning/dashboards"
)
SUBGROUP = {"model_version": "3", "group_type": "airline", "group_value": "AA"}


def registry_for(metrics_dir) -> CollectorRegistry:
    registry = CollectorRegistry()
    registry.register(MonitoringCollector(metrics_dir))
    return registry


def write_drift(metrics_dir: Path) -> None:
    results = pd.DataFrame(
        [
            {
                "feature": "ORIGIN",
                "test": "PSI",
                "statistic": 0.31,
                "p_value": np.nan,
                "drifted": True,
            },
            {
                "feature": "DISTANCE",
                "test": "KS",
                "statistic": 0.04,
                "p_value": 0.2,
                "drifted": False,
            },
        ]
    )
    write_drift_output(
        results,
        metrics_dir / "drift.json",
        n_reference_rows=10_000,
        n_current_rows=250,
    )


def write_round(metrics_dir: Path, round_id: str, f1_macro: float) -> Path:
    path = metrics_dir / "rounds" / f"round_{round_id}.json"
    metrics = {
        "accuracy": 0.7,
        "n_samples": 120,
        "f1_macro": f1_macro,
        "f1_on_time": 0.8,
        "f1_moderate_delay": 0.5,
        "f1_severe_delay": float("nan"),
        "label_coverage": 0.9,
        "confusion_matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 0]],
    }
    subgroups = [
        {
            "group_type": "airline",
            "group_value": "AA",
            "n_samples": 40,
            "f1_macro": 0.55,
            "accuracy": 0.6,
            "recall_macro": 0.5,
            "recall": {
                "on_time": 0.7,
                "moderate_delay": 0.3,
                "severe_delay": float("nan"),
            },
        }
    ]
    write_round_metrics(
        path,
        round_id,
        0.9,
        {"3": metrics},
        {"3": "run-abc"},
        subgroups_by_version={"3": subgroups},
        min_subgroup_samples=30,
    )
    return path


def test_drift_metrics(tmp_path):
    write_drift(tmp_path)
    reg = registry_for(tmp_path)

    psi = {"feature": "ORIGIN", "test": "PSI"}
    ks = {"feature": "DISTANCE", "test": "KS"}
    assert reg.get_sample_value("flight_feature_drift_statistic", psi) == 0.31
    assert reg.get_sample_value("flight_feature_drifted", psi) == 1.0
    assert reg.get_sample_value("flight_feature_drifted", ks) == 0.0
    assert reg.get_sample_value("flight_feature_drift_p_value", ks) == 0.2
    assert reg.get_sample_value("flight_feature_drift_p_value", psi) is None
    assert (
        reg.get_sample_value("flight_feature_drift_rows", {"dataset": "current"}) == 250
    )
    assert reg.get_sample_value("flight_feature_drift_last_run_timestamp_seconds") > 0
    assert reg.get_sample_value("flight_monitoring_source_up", {"source": "drift"}) == 1


def test_round_and_subgroup_metrics(tmp_path):
    write_round(tmp_path, "4", 0.65)
    reg = registry_for(tmp_path)

    version = {"model_version": "3"}
    assert reg.get_sample_value("flight_model_f1_macro", version) == 0.65
    assert reg.get_sample_value("flight_model_accuracy", version) == 0.7
    assert reg.get_sample_value("flight_model_label_coverage", version) == 0.9
    assert (
        reg.get_sample_value(
            "flight_model_f1_class", {**version, "class": "moderate_delay"}
        )
        == 0.5
    )
    # NaN in the source (null in JSON) is skipped, not exported as 0
    assert (
        reg.get_sample_value(
            "flight_model_f1_class", {**version, "class": "severe_delay"}
        )
        is None
    )
    assert reg.get_sample_value("flight_subgroup_f1_macro", SUBGROUP) == 0.55
    assert reg.get_sample_value("flight_subgroup_recall", SUBGROUP) == 0.5
    assert reg.get_sample_value("flight_subgroup_n_samples", SUBGROUP) == 40
    assert (
        reg.get_sample_value(
            "flight_subgroup_class_recall", {**SUBGROUP, "class": "on_time"}
        )
        == 0.7
    )
    assert (
        reg.get_sample_value(
            "flight_subgroup_class_recall", {**SUBGROUP, "class": "severe_delay"}
        )
        is None
    )
    assert reg.get_sample_value("flight_model_evaluation_round_info", {"round_id": "4"})
    assert (
        reg.get_sample_value("flight_monitoring_source_up", {"source": "evaluation"})
        == 1
    )


def test_only_newest_round_is_exported(tmp_path):
    old = write_round(tmp_path, "1", 0.4)
    write_round(tmp_path, "2", 0.6)
    # evaluated_at decides, not the file name or mtime
    data = json.loads(old.read_text())
    data["evaluated_at"] = "2099-01-01T00:00:00+00:00"
    old.write_text(json.dumps(data))
    os.utime(old, (0, 0))

    reg = registry_for(tmp_path)
    assert reg.get_sample_value("flight_model_f1_macro", {"model_version": "3"}) == 0.4
    assert reg.get_sample_value("flight_model_evaluation_round_info", {"round_id": "1"})
    assert (
        reg.get_sample_value("flight_model_evaluation_round_info", {"round_id": "2"})
        is None
    )


def test_missing_directory_reports_sources_down(tmp_path):
    reg = registry_for(tmp_path / "does-not-exist")
    for source in ("drift", "evaluation"):
        assert (
            reg.get_sample_value("flight_monitoring_source_up", {"source": source}) == 0
        )
    assert (
        reg.get_sample_value(
            "flight_feature_drifted", {"feature": "ORIGIN", "test": "PSI"}
        )
        is None
    )


def test_malformed_files_do_not_break_scrape(tmp_path):
    (tmp_path / "drift.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "rounds").mkdir()
    (tmp_path / "rounds" / "round_1.json").write_text("[]", encoding="utf-8")
    write_round(tmp_path, "2", 0.6)  # a valid round next to a broken one still loads

    reg = registry_for(tmp_path)
    assert reg.get_sample_value("flight_monitoring_source_up", {"source": "drift"}) == 0
    assert (
        reg.get_sample_value("flight_monitoring_source_up", {"source": "evaluation"})
        == 1
    )
    assert reg.get_sample_value("flight_model_f1_macro", {"model_version": "3"}) == 0.6


@pytest.mark.parametrize("results", [5, "PSI", {"feature": "ORIGIN"}])
def test_non_list_drift_results_do_not_break_scrape(tmp_path, results):
    drift = {"results": results, "n_reference_rows": 100, "n_current_rows": 10}
    (tmp_path / "drift.json").write_text(json.dumps(drift), encoding="utf-8")

    reg = registry_for(tmp_path)
    assert reg.get_sample_value("flight_monitoring_source_up", {"source": "drift"}) == 1
    assert (
        reg.get_sample_value("flight_feature_drift_rows", {"dataset": "current"}) == 10
    )
    assert not any(
        s.name == "flight_feature_drift_statistic"
        for family in reg.collect()
        for s in family.samples
    )


@pytest.mark.parametrize("subgroups", [5, "airline", {"group_type": "airline"}])
def test_non_list_subgroups_do_not_break_scrape(tmp_path, subgroups):
    (tmp_path / "rounds").mkdir()
    round_data = {
        "round_id": "1",
        "models": {"3": {"f1_macro": 0.6, "subgroups": subgroups}},
    }
    (tmp_path / "rounds" / "round_1.json").write_text(
        json.dumps(round_data), encoding="utf-8"
    )

    reg = registry_for(tmp_path)
    assert reg.get_sample_value("flight_model_f1_macro", {"model_version": "3"}) == 0.6
    assert not any(
        s.name == "flight_subgroup_f1_macro"
        for family in reg.collect()
        for s in family.samples
    )


@pytest.mark.parametrize(
    "dashboard",
    ["grafana_input_feature_drift.json", "grafana_model_subgroup_performance.json"],
)
def test_dashboard_metrics_are_exported(tmp_path, dashboard):
    """Every flight_* metric the dashboard queries must come from the exporter."""
    write_drift(tmp_path)
    write_round(tmp_path, "1", 0.6)
    exported = {family.name for family in registry_for(tmp_path).collect()}

    text = (DASHBOARD_DIR / dashboard).read_text(encoding="utf-8")
    # Digits matter: without them flight_model_f1_* never matches and is not checked
    queried = set(re.findall(r"\bflight_[a-z0-9_]+\b", text))
    assert queried, "dashboard queries no flight_* metrics"
    assert queried <= exported, f"not exported: {sorted(queried - exported)}"

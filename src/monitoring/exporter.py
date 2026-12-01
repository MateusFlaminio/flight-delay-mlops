"""Prometheus exporter for offline monitoring results (drift and per-round performance).

The monitoring jobs write strict-JSON files into one directory (MONITORING_DIR):
    drift.json          <- drift_detection --output (rewritten by the scheduled job)
    rounds/*.json       <- evaluation --output-metrics, one file per evaluated round

This exporter re-reads those files on every scrape and publishes them as gauges
with the names Grafana dashboards 2 (input feature drift) and 3 (model and
subgroup performance) query. It holds no state of its own: a missing or broken
file only sets flight_monitoring_source_up{source=...} to 0 and never raises.
Only the newest round (by evaluated_at) is exported; Prometheus keeps the
history, so the "over time" panels show one step per evaluated round.

Usage:
    python -m src.monitoring.exporter [--metrics-dir data/monitoring] [--port 9101]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import threading
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

from prometheus_client import CollectorRegistry, start_http_server
from prometheus_client.core import GaugeMetricFamily
from prometheus_client.registry import Collector

logger = logging.getLogger(__name__)

DEFAULT_METRICS_DIR = "data/monitoring"
DEFAULT_PORT = 9101
DRIFT_FILE = "drift.json"
ROUNDS_DIR = "rounds"

# Global model metrics in the evaluation JSON -> exported gauge name
MODEL_METRICS = {
    "f1_macro": "flight_model_f1_macro",
    "accuracy": "flight_model_accuracy",
    "n_samples": "flight_model_n_samples",
    "label_coverage": "flight_model_label_coverage",
}
# Subgroup record keys -> exported gauge name
SUBGROUP_METRICS = {
    "f1_macro": "flight_subgroup_f1_macro",
    "recall_macro": "flight_subgroup_recall",
    "accuracy": "flight_subgroup_accuracy",
    "n_samples": "flight_subgroup_n_samples",
}
CLASS_LABELS = ["on_time", "moderate_delay", "severe_delay"]
SUBGROUP_LABELS = ["model_version", "group_type", "group_value"]


def _number(value: Any) -> float | None:
    """Return a finite float, or None for null/NaN/inf/non-numeric values (never 0)."""
    if isinstance(value, bool):
        return float(value)
    if not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _timestamp(value: Any) -> float | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value).timestamp()
    except ValueError:
        return None


def _load_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        # Normal until the first job run; source_up already reports it
        logger.debug("Monitoring file %s does not exist yet", path)
        return None
    except (OSError, ValueError) as exc:
        logger.warning("Could not read monitoring file %s: %s", path, exc)
        return None
    if not isinstance(data, dict):
        logger.warning("Monitoring file %s is not a JSON object", path)
        return None
    return data


def _records(value: Any) -> list[dict]:
    """The dict entries of a JSON list; anything else (dict, string, number) -> []."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _latest_round(rounds_dir: Path) -> dict | None:
    """Newest readable round file by evaluated_at (file mtime as a fallback)."""
    candidates: list[tuple[float, dict]] = []
    for path in rounds_dir.glob("*.json"):
        data = _load_json(path)
        if data is None or not isinstance(data.get("models"), dict):
            continue
        evaluated = _timestamp(data.get("evaluated_at"))
        candidates.append((evaluated or path.stat().st_mtime, data))
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


class MonitoringCollector(Collector):
    """Expose drift.json and the newest rounds/*.json as Prometheus gauges."""

    def __init__(self, metrics_dir: str | Path) -> None:
        self.metrics_dir = Path(metrics_dir)

    def collect(self) -> Iterator[GaugeMetricFamily]:
        source_up = GaugeMetricFamily(
            "flight_monitoring_source_up",
            "1 if the monitoring results file was read successfully, else 0",
            labels=["source"],
        )
        drift = _load_json(self.metrics_dir / DRIFT_FILE)
        source_up.add_metric(["drift"], 0.0 if drift is None else 1.0)
        if drift is not None:
            yield from self._drift_metrics(drift)

        round_data = _latest_round(self.metrics_dir / ROUNDS_DIR)
        source_up.add_metric(["evaluation"], 0.0 if round_data is None else 1.0)
        if round_data is not None:
            yield from self._round_metrics(round_data)
        yield source_up

    @staticmethod
    def _drift_metrics(data: dict) -> Iterator[GaugeMetricFamily]:
        statistic = GaugeMetricFamily(
            "flight_feature_drift_statistic",
            "Drift statistic per input feature and test (PSI, JS or KS)",
            labels=["feature", "test"],
        )
        p_value = GaugeMetricFamily(
            "flight_feature_drift_p_value",
            "KS test p-value per numerical input feature",
            labels=["feature", "test"],
        )
        drifted = GaugeMetricFamily(
            "flight_feature_drifted",
            "1 if the feature/test exceeded its drift threshold, else 0",
            labels=["feature", "test"],
        )
        for result in _records(data.get("results")):
            labels = [str(result.get("feature")), str(result.get("test"))]
            if (value := _number(result.get("statistic"))) is not None:
                statistic.add_metric(labels, value)
            if (value := _number(result.get("p_value"))) is not None:
                p_value.add_metric(labels, value)
            if (value := _number(result.get("drifted"))) is not None:
                drifted.add_metric(labels, value)
        yield from (statistic, p_value, drifted)

        rows = GaugeMetricFamily(
            "flight_feature_drift_rows",
            "Rows compared in the last drift run",
            labels=["dataset"],
        )
        for dataset in ("reference", "current"):
            if (value := _number(data.get(f"n_{dataset}_rows"))) is not None:
                rows.add_metric([dataset], value)
        yield rows

        if (ts := _timestamp(data.get("evaluated_at"))) is not None:
            yield GaugeMetricFamily(
                "flight_feature_drift_last_run_timestamp_seconds",
                "Unix time of the last drift run",
                value=ts,
            )

    @staticmethod
    def _round_metrics(data: dict) -> Iterator[GaugeMetricFamily]:
        model = {
            key: GaugeMetricFamily(
                name, f"Latest round {key} per model version", labels=["model_version"]
            )
            for key, name in MODEL_METRICS.items()
        }
        f1_class = GaugeMetricFamily(
            "flight_model_f1_class",
            "Latest round F1 per class and model version",
            labels=["model_version", "class"],
        )
        subgroup = {
            key: GaugeMetricFamily(
                name, f"Latest round subgroup {key}", labels=SUBGROUP_LABELS
            )
            for key, name in SUBGROUP_METRICS.items()
        }
        class_recall = GaugeMetricFamily(
            "flight_subgroup_class_recall",
            "Latest round recall per subgroup and class",
            labels=[*SUBGROUP_LABELS, "class"],
        )

        for version, metrics in data["models"].items():
            if not isinstance(metrics, dict):
                continue
            version = str(version)
            for key, family in model.items():
                if (value := _number(metrics.get(key))) is not None:
                    family.add_metric([version], value)
            for label in CLASS_LABELS:
                if (value := _number(metrics.get(f"f1_{label}"))) is not None:
                    f1_class.add_metric([version, label], value)

            for record in _records(metrics.get("subgroups")):
                labels = [
                    version,
                    str(record.get("group_type")),
                    str(record.get("group_value")),
                ]
                for key, family in subgroup.items():
                    if (value := _number(record.get(key))) is not None:
                        family.add_metric(labels, value)
                recall = record.get("recall")
                for label, raw in recall.items() if isinstance(recall, dict) else []:
                    if (value := _number(raw)) is not None:
                        class_recall.add_metric([*labels, str(label)], value)

        yield from model.values()
        yield f1_class
        yield from subgroup.values()
        yield class_recall

        info = GaugeMetricFamily(
            "flight_model_evaluation_round_info",
            "Round currently exported (always 1)",
            labels=["round_id"],
        )
        info.add_metric([str(data.get("round_id"))], 1.0)
        yield info
        if (ts := _timestamp(data.get("evaluated_at"))) is not None:
            yield GaugeMetricFamily(
                "flight_model_last_evaluation_timestamp_seconds",
                "Unix time the exported round was evaluated",
                value=ts,
            )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics-dir",
        type=Path,
        default=Path(os.getenv("MONITORING_DIR", DEFAULT_METRICS_DIR)),
        help="Directory with drift.json and rounds/*.json",
    )
    parser.add_argument(
        "--port", type=int, default=int(os.getenv("EXPORTER_PORT", DEFAULT_PORT))
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    registry = CollectorRegistry()
    registry.register(MonitoringCollector(args.metrics_dir))
    start_http_server(args.port, registry=registry)
    logger.info("Serving %s on :%d/metrics", args.metrics_dir, args.port)
    threading.Event().wait()


if __name__ == "__main__":
    main()

# Improvements, Fixes and Missing Features

This is a backlog based on a full read of the repository on 30 November 2026, checked against
[`project_statement.md`](project_statement.md). The final submission is due on 11 December.

**Priority legend**

- **P0**: blocks a mandatory requirement or puts grading at risk. Do before submission.
- **P1**: important for reliability, correctness, or the bonus.
- **P2**: nice to have / technical debt.

---

## 1. Requirement coverage

| Requirement (project statement) | Status | Notes |
| ------------------------------- | ------ | ----- |
| Reproducible preprocessing | Done | DVC stages `preprocess` → `build_features` |
| Experiment tracking (MLflow) | Done | Params, metrics, report, confusion matrix, data hash |
| Model registry with promotion | Done | `@staging` → `@production` aliases |
| Git / GitHub workflow | Done | PR template, conventional commits, feature branches |
| Automated tests + training in GitHub Actions | Done | Workflows 1–3 |
| Dockerised inference + CD | Done | Workflows 1, 4; VM2 compose |
| `/classify` batch API, validation, unseen categories | Done | Pydantic schemas; `-1` / `0` fallbacks |
| Overall performance monitoring | Partial | `src/monitoring/evaluation.py` logs to MLflow, but nothing reaches Grafana |
| Subgroup monitoring (airline, origin airport) | Partial | Computed by `evaluation.py` (JSON + MLflow); not exported to Grafana yet |
| Input feature drift detection | Partial | CLI exists; not scheduled, not exported to Prometheus |
| Performance drift over time | Partial | Per-round MLflow runs only |
| **Alerting strategy** | **Missing** | Only recording rules, no alert rules or notifications |
| Technical report | **Missing** | `docs/technical_report.md` is empty |
| Self- and peer-assessment | Missing | Not in the repository |
| Bonus: DVC data versioning | Done | Raw data and joined live data versioned on R2 |
| Bonus: Continuous training | Missing | No retraining trigger or workflow |

---

## 2. Missing features

### P0: Metrics exporter for drift and round/subgroup performance
- **Evidence:** `grafana_input_feature_drift.json` queries `flight_feature_drift_statistic` and `flight_feature_drifted`. `grafana_model_subgroup_performance.json` queries `flight_model_f1_macro`, `flight_model_accuracy`, `flight_model_f1_class`, `flight_model_label_coverage` and `flight_subgroup_*`. No code produces these metrics. `prometheus/prometheus.yml` only scrapes `serving-api`.
- **Impact:** two of the three dashboards are empty, so monitoring can't be demonstrated.
- **Fix:** add a small exporter (a `prometheus_client` HTTP server, or Pushgateway, or node-exporter textfile). It should read the JSON outputs of `drift_detection --output x.json` and `evaluation --output-metrics y.json` and expose the metric names the dashboards expect. Add it to the VM2 compose file and as a scrape target.
- **Subgroup mapping:** each entry of `models[<version>].subgroups[]` in the evaluation JSON maps 1:1 to dashboard 3. Its `group_type` (`airline` | `origin`) and `group_value` keys become labels next to `model_version`, and `f1_macro`, `recall_macro` and `n_samples` become `flight_subgroup_f1_macro`, `flight_subgroup_recall` and `flight_subgroup_n_samples`. The per-class `recall` dict can optionally be published as `flight_subgroup_class_recall{class=...}`. Skip `null` values (a class absent from the group) instead of exporting them as 0.
- **Exporter only reads JSON:** it should not run `evaluation.py` itself. Evaluation is a one-shot job per round (when labels are released) and always logs to MLflow, so running it periodically would create duplicate `round_<id>` runs.

### ~~P0: Subgroup performance (operating airline, origin airport)~~ (done 30 Nov 2026)
- `compute_subgroup_metrics` in `src/monitoring/evaluation.py` scores each airline (`group_type="airline"`) and origin airport (`group_type="origin"`) per model version. A group needs at least `--min-subgroup-samples` scored flights (default 30).
- The `--output-metrics` JSON has a top-level `subgroup_min_samples` and, per model, `subgroups: [{group_type, group_value, n_samples, f1_macro, accuracy, recall_macro, recall: {on_time, moderate_delay, severe_delay}}]`, with `null` for a class absent from the group (also left out of `recall_macro`). MLflow gets a `subgroups_round_<id>.json` artifact and the `subgroup_<type>_count` / `subgroup_<type>_f1_macro_min` metrics.
- Tests are in `tests/test_evaluation.py`. Still open: exporting to Prometheus (see the exporter item above).

### P0: Alerting
- **Evidence:** `prometheus/rules.yml` defines only recording rules. There is no Alertmanager and there are no Grafana contact points or alert rules.
- **Fix:** add alert rules for model not ready, a high 5xx rate, prediction PSI above a threshold, any feature drifted for N minutes, a macro-F1 drop versus the reference, a subgroup F1 below a threshold, and low label coverage. Route them to one channel (Grafana contact point or webhook) and document the thresholds and the reasons behind them.

### P0: Technical report and assessments
- `docs/technical_report.md` is empty. It needs the dataset/preprocessing, model and training strategy, pipeline design, monitoring approach, and results/reflection sections. The self- and peer-assessment documents are also not present.

### P1: Continuous training (bonus)
- There is no `5_continuous_training.yml` and no trigger from drift or degradation alerts (the plan was a Grafana webhook → `workflow_dispatch`).
- The quality gate is an absolute threshold. There's no champion-vs-challenger comparison against the current `@production` model on the newest labelled data.
- Retraining doesn't use the newly versioned `data/joined/` data yet.

### P1: Evaluate rounds from `/labels` (request_id) data
- `evaluate_round` only supports label files joined on the 5 `JOIN_KEYS` (BTS backtests). Live ground truth arrives at `POST /labels` keyed by `request_id` (`active_labels.jsonl` → VM1 `join_and_stage.py` → `data/joined/joined_*.parquet` with list columns).
- **Fix:** add a loader that explodes those list columns into one row per flight (`y_true`, `y_pred`, `model_version`, `OP_UNIQUE_CARRIER`, `ORIGIN`) and passes them to `evaluate_joined_round(joined, round_id, n_labels=...)`, which already handles scoring, subgroups, MLflow and the JSON.

### P1: Scheduled drift detection on VM2
- `drift_detection.py` supports `--save-reference-sample` and JSON output, but no cron, compose service or workflow runs it against the `request_logs` volume.

### P1: `src/monitoring/delayed_labels.py` is an empty placeholder
- Either implement the label-ingestion helper it was meant to be, or delete it.

### P2: Model quality
- `MonthlySplit` cross-validation and hyperparameter search are not used in `train.py`. Training uses a single hold-out month and fixed parameters.
- No other model families have been tried yet (LightGBM, XGBoost, CatBoost, or HGB with native `categorical_features`).
- Feature ideas noted in the code: days to nearest holiday, Time2Vec, historical carrier/airport delay rates, and route-level features. These must use pre-departure information only.

---

## 3. Bugs and inconsistencies

| Pri | Issue | Evidence | Suggested fix |
| --- | ----- | -------- | ------------- |
| P0 | Training in CD uses only 10 % of the data | `2_continuous_delivery.yml` passes `--sample-frac 0.1`, and its comment says to remove it after the checkpoint | Remove it, or make it a workflow input |
| P1 | VM2 inference data path mismatch | Compose mounts `../../data/inference`, but `vm2_setup.sh` defaults `DATA_DIR` to `serving/data/inference` and the `dvc_setup.sh` example uses the same wrong path | Align on `data/inference` (or a single absolute host path) |
| P1 | Uncommitted VM2 compose change adds an external `mlflow_shared` network to Grafana | `infrastructure/vm2_production/docker-compose.yml` (working tree) | MLflow runs on VM1, another host, so this network probably isn't needed. `docker compose up` fails if the network doesn't exist. Confirm the intent before committing |
| P1 | `/labels` has no authentication | `serving/app.py` `receive_labels` | Add an API key header check (env var). Bad labels end up in versioned and training data |
| P2 | Notebook 01 describes class 0 = early | The current preprocessing maps early → `on_time` (1) | Re-run the notebook or add a note |
| P2 | `requires-python = ">=3.11"`, but the code needs 3.14 | `train.py` uses `except A, B:` (PEP 758); Ruff targets `py314` | Set `requires-python = ">=3.14"` |
| P2 | Packages imported directly but not declared | `import yaml` (`train.py`) and `joblib` (`build_features.py`) only come in through mlflow / scikit-learn | Add `pyyaml` and `joblib` to the dependencies |
| P2 | Training container rebuilds `features.parquet`, which training doesn't use | `training/entrypoint.sh` runs a full `dvc repro`, while `train.py` reads `flights_clean.parquet` | Use `dvc repro preprocess`, or drop the `build_features` output from the training path |
| P2 | Constant `EARLY = 0` is unused | `src/data/preprocess.py` | Remove it |

---

## 4. Code quality and technical debt

- **Duplicated constants.** The class-label mapping is defined in `src/models/train.py`, `serving/app.py` and `src/monitoring/evaluation.py`. The default model name is defined in `serving/app.py` (with a FIXME) and in `src/models/registry.py`. `_filter_live_rows` exists in both `drift_detection.py` and `evaluation.py`. Move them to one shared module, for example `src/constants.py`.
- **Two parallel inference logs.** There's a per-flight request log (`REQUEST_LOG_DIR`, joined on flight keys by `evaluation.py`) and a batch-level `active.jsonl` (`INFERENCE_LOG_DIR`, joined on `request_id` by `join_and_stage.py`). They use different schemas and different join strategies. Pick one source of truth, or document clearly which one each consumer uses.
- **Categorical encoding.** Alphabetical integer codes impose an arbitrary order on high-cardinality airports. Try HGB native categorical support, or target/frequency encoding fit inside the pipeline.
- **Timezones.** Scheduled times are local. A `TODO` in `build_features.py` calls for a team decision on this.
- **Model serialization coupling.** Models are cloudpickled with `code_paths=src`, so renaming or moving classes in `src/` can break loading of older registered versions. Keep `FlightFeatures` backward-compatible, or version it.
- **Data retention.** The `request_logs` volume grows without limit. `data/pending/` on VM1 isn't backed up, and pending rows never expire.
- **Leftover comments.** Some informal comments and `IDEA`/`TODO` notes remain in `build_features.py` and `serving/app.py`. Clean them up before submission.

---

## 5. Infrastructure, CI/CD and security

- **Pin images.** `prom/prometheus:latest`, `grafana/grafana:latest` and `ghcr.io/astral-sh/uv:latest` should be pinned for reproducibility.
- **Container hardening.** The serving image runs as root and the compose services have no resource limits.
- **Example secrets.** `infrastructure/vm2_production/.env.example` contains a real-looking Grafana password, and the VM1 example has `changeme123`. Use obvious placeholders.
- **Test coverage.** `pytest-cov` is installed but CI doesn't report coverage or enforce a threshold.
- **Duplicated smoke tests.** Workflows 2 and 3 run the same health and inference check. Workflow 3 could instead compare staging against production on a fixed labelled sample (a shadow or champion/challenger check).
- **Rollback.** If the health check fails after deployment, workflow 4 doesn't roll back to the previous `:production` image or model version. Add an automatic rollback step, or document the manual procedure (`python -m src.models.registry <previous_version>`).
- **Integration test.** No test brings up the VM2 compose stack, for example to check the Prometheus rules (`promtool check rules`) or the dashboard JSON.
- **Branch protection / required reviews.** These are described in the work plan. Confirm they're enabled on `main` and `dev`.

---

## 6. Documentation

- `README.md`, `docs/architecture.md`, `docs/dvc_live.md` and `docs/dataset_versioning.md` were rewritten or updated on 30 November 2026.
- The workflow names in `docs/work_plan/` (`ci.yml` / `cd.yml`) are out of date. The work plans are historical, so leaving them is acceptable.
- `docs/api_reference.md` documents only the request log. Add the request/response schemas for `/classify`, `/labels` and `/health` and the error codes (422/500/503).
- Document the alert thresholds and the reasons for them once alerting exists. This is a grading point.

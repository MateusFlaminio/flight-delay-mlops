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
| Overall performance monitoring | Done | `evaluation.py` → MLflow + `rounds/*.json` → exporter → Grafana dashboard 3 (run manually per round) |
| Subgroup monitoring (airline, origin airport) | Done | `evaluation.py` subgroups → exporter → Grafana dashboard 3 |
| Input feature drift detection | Done | `monitoring-jobs` reruns it every 15 min on the last 7 days of logs → exporter → Grafana dashboard 2 |
| Performance drift over time | Done | Per-round MLflow runs; Prometheus keeps the exported per-round history for dashboard 3 |
| Alerting strategy | Done | 11 Prometheus alert rules → Alertmanager → local webhook logger; promtool unit tests in CI; thresholds in `architecture.md` §8 |
| Technical report | **Missing** | `docs/technical_report.md` is empty |
| Self- and peer-assessment | Missing | Not in the repository |
| Bonus: DVC data versioning | Done | Raw data and joined live data versioned on R2 |
| Bonus: Continuous training | Partly | Workflow 5, the alert trigger and the champion comparison (`compare.py`) exist; live data reaches training in workflows 2 and 5 (needs `vars.VM1_REPO_DIR`); not yet run end to end |

---

## 2. Missing features

### ~~P0: Metrics exporter for drift and round/subgroup performance~~ (done 30 Nov 2026)
- `src/monitoring/exporter.py` is a `prometheus_client` HTTP server (`monitoring-exporter` on VM2, port 9101, scraped by the `monitoring-exporter` job). On every scrape it re-reads `drift.json` and the newest `rounds/*.json` (by `evaluated_at`) from the `monitoring_data` volume and publishes the names dashboards 2 and 3 query: `flight_feature_drift_*`, `flight_feature_drifted`, `flight_model_*`, and `flight_subgroup_{f1_macro,recall,accuracy,n_samples,class_recall}`. It also publishes `flight_monitoring_source_up{source}` and the last-run timestamps that the new "Monitoring Pipeline Freshness" panels use. `null` values are skipped, and broken files never fail a scrape.
- It only reads JSON and never runs `evaluation.py`, which is a one-shot job per round that always logs to MLflow.
- `tests/test_exporter.py` checks that every `flight_*` metric the two dashboards query is actually exported.

### ~~P0: Subgroup performance (operating airline, origin airport)~~ (done 30 Nov 2026)
- `compute_subgroup_metrics` in `src/monitoring/evaluation.py` scores each airline (`group_type="airline"`) and origin airport (`group_type="origin"`) per model version. A group needs at least `--min-subgroup-samples` scored flights (default 30).
- The `--output-metrics` JSON has a top-level `subgroup_min_samples` and, per model, `subgroups: [{group_type, group_value, n_samples, f1_macro, accuracy, recall_macro, recall: {on_time, moderate_delay, severe_delay}}]`, with `null` for a class absent from the group (also left out of `recall_macro`). MLflow gets a `subgroups_round_<id>.json` artifact and the `subgroup_<type>_count` / `subgroup_<type>_f1_macro_min` metrics.
- Tests are in `tests/test_evaluation.py`. Exported by `src/monitoring/exporter.py` (see above).

### ~~P0: Alerting~~ (done 1 Dec 2026)
- `prometheus/alerts.yml` has 11 rules in four components: serving (API down, model not ready, 5xx > 5 %), drift (live prediction PSI > 0.2, feature drifted for 30 min), performance (macro-F1 drop > 0.05 versus the model's test score, below the 0.33 quality gate, subgroup F1 more than 0.15 below overall, label coverage < 80 %) and monitoring (stale drift job, exporter down). Each rule has a `critical`/`warning` severity and `summary`/`description`/`action` annotations.
- Alertmanager (`alertmanager/alertmanager.yml`) groups and routes by severity (critical: 10 s / every 1 h, warning: 1 min / every 12 h), with inhibition rules, to `alert-webhook-logger` (`src/monitoring/alert_webhook.py`). That logs each notification and appends it to `alerts.jsonl`. Grafana has an Alertmanager datasource.
- The API exports `flight_delay_model_reference_f1_macro{model_version}` (the training run's `test_f1_macro`) as the reference for the F1-drop alert.
- Demonstration: the promtool unit tests in `prometheus/tests/alerts_test.yml` run in the `alert-rules` job of workflow 1, together with `amtool` config and routing checks. `tests/test_alerts.py` checks that every metric an alert reads is produced. Thresholds and the reasons behind them are in `architecture.md` §8.

### P2: Real notification channel
- Alerts only reach the local webhook logger (container logs and `alerts.jsonl`). Nobody is notified unless they look.
- **Fix:** add a Discord or Slack receiver to `alertmanager.yml` (`discord_configs` / `slack_configs`), with the webhook URL from VM2's `.env` (for example `ALERT_WEBHOOK_URL`, read through `*_url_file` so it isn't committed). Keep the logger as a second receiver (`continue: true`) so there is still an audit trail.

### P0: Technical report and assessments
- `docs/technical_report.md` is empty. It needs the dataset/preprocessing, model and training strategy, pipeline design, monitoring approach, and results/reflection sections. The self- and peer-assessment documents are also not present.

### P1: Continuous training (bonus), partly done (3 Dec 2026)
- Done: `5_continuous_training.yml` (retrain in the training container, compare, promote on `main`, dispatch workflow 4) and the alert trigger (`alert_webhook.py` → `workflow_dispatch` on `main`, with a cooldown; token from the `RETRAIN_DISPATCH_TOKEN` secret via workflow 4). Workflow 5 runs with `pipefail` and compares/promotes the exact version it trained. See `architecture.md` §6.
- Done: `src/models/compare.py`, the refit-aware champion-vs-challenger comparison (pre-refit predictions of the new model vs the champion on months it never trained on). It uses a non-inferiority rule (at most 0.01 worse, ≥ 2 000 flights, subgroups ≥ 200 flights); see `architecture.md` §6.
- Done: retraining uses the versioned `data/joined/`. Workflows 2 and 5 copy the committed `data/joined.dvc` from VM1's clone (`fetch_joined_pointer.sh`, `vars.VM1_REPO_DIR`), and the training container pulls it strictly from R2. `train.py` adds the live flights.
- Untested end to end: needs the PAT in VM2's `.env` and a manual run on `main`.

### P1: Evaluate rounds from `/labels` (request_id) data
- `evaluate_round` only supports label files joined on the 5 `JOIN_KEYS` (BTS backtests). Live ground truth arrives at `POST /labels` keyed by `request_id` (`active_labels.jsonl` → VM1 `join_and_stage.py` → `data/joined/joined_*.parquet` with list columns).
- **Fix:** add a loader that explodes those list columns into one row per flight (`y_true`, `y_pred`, `model_version`, `OP_UNIQUE_CARRIER`, `ORIGIN`) and passes them to `evaluate_joined_round(joined, round_id, n_labels=...)`, which already handles scoring, subgroups, MLflow and the JSON.

### ~~P1: Scheduled drift detection on VM2~~ (done 30 Nov 2026)
- The `monitoring-jobs` compose service reruns `drift_detection` every `DRIFT_INTERVAL_SECONDS` (default 900) on the last `DRIFT_WINDOW_DAYS` (default 7) of the `request_logs` volume, using the new `--window-days` flag, and writes `drift.json` to the `monitoring_data` volume.
- Still manual: building `reference_sample.parquet` and copying it into the volume once (see `docs/architecture.md` §8).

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
| ~~P0~~ Done (6 Dec 2026) | Training in CD used only a random 10 % of the data | `2_continuous_delivery.yml` passed `--sample-frac 0.1` | Replaced by a memory budget in `params.yaml → training` (newest `max_train_rows` flights, live first, plus `history_rows` older flights for the delay history), with `--memory=3g` on the training container. Full data does not fit in VM1's 4 GB (≈11 GB); the measured F1 is the same. Workflow 5 (PR #28) still needs `--memory=3g` once both are merged |
| ~~P1~~ Done (8 Dec 2026) | VM2 inference data path mismatch | Compose mounted `../../data/inference` (relative), `vm2_setup.sh` used `serving/data/inference`, and VM2 ran with an uncommitted compose edit. Deploying from the runner's checkout would have put the logs where `git clean` deletes them | Compose mounts `${INFERENCE_DATA_DIR:-../../serving/data/inference}`. Workflow 4 passes an absolute `vars.INFERENCE_DATA_DIR` and refuses to deploy without a valid one |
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
- **Data retention.** The `request_logs` volume grows without limit. `data/pending/` on VM1 isn't backed up, and pending rows never expire. Prometheus retention is time-based only (`PROMETHEUS_RETENTION_TIME`, default `1y`). There's no `--storage.tsdb.retention.size` cap, and the `prometheus_data` volume isn't backed up.
- **Leftover comments.** Some informal comments and `IDEA`/`TODO` notes remain in `build_features.py` and `serving/app.py`. Clean them up before submission.

---

## 5. Infrastructure, CI/CD and security

- **Pin images.** `grafana/grafana:latest` and `ghcr.io/astral-sh/uv:latest` should be pinned for reproducibility (Prometheus `v3.16.0` and Alertmanager `v0.35.1` are pinned, and CI uses the same tags).
- **Container hardening.** The serving image runs as root and the compose services have no resource limits.
- **Example secrets.** `infrastructure/vm2_production/.env.example` contains a real-looking Grafana password, and the VM1 example has `changeme123`. Use obvious placeholders.
- **Test coverage.** `pytest-cov` is installed but CI doesn't report coverage or enforce a threshold.
- **Duplicated smoke tests.** Workflows 2 and 3 run the same health and inference check. Workflow 3 could instead compare staging against production on a fixed labelled sample (a shadow or champion/challenger check).
- **Rollback.** If the health check fails after deployment, workflow 4 doesn't roll back to the previous `:production` image or model version. Add an automatic rollback step, or document the manual procedure (`python -m src.models.registry <previous_version>`).
- **Integration test.** No test brings up the VM2 compose stack. Prometheus rules and the Alertmanager config are checked and unit-tested with `promtool` / `amtool` in workflow 1, but the dashboard JSON is only checked by `tests/test_exporter.py`.
- **Branch protection / required reviews.** These are described in the work plan. Confirm they're enabled on `main` and `dev`.

---

## 6. Documentation

- `README.md`, `docs/architecture.md`, `docs/dvc_live.md` and `docs/dataset_versioning.md` were rewritten or updated on 30 November 2026.
- The workflow names in `docs/work_plan/` (`ci.yml` / `cd.yml`) are out of date. The work plans are historical, so leaving them is acceptable.
- `docs/api_reference.md` documents only the request log. Add the request/response schemas for `/classify`, `/labels` and `/health` and the error codes (422/500/503).
- ~~Document the alert thresholds and the reasons for them.~~ Done in `architecture.md` §8 (Alerting).

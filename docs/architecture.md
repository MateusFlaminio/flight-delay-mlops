# Architecture

This document describes how the flight delay severity system is built: data, model,
serving, CI/CD, and monitoring. For the assignment itself see
[`project_statement.md`](project_statement.md); for known gaps see
[`improvements.md`](improvements.md).

## 1. Overview

```mermaid
flowchart LR
    dev[Developer] -->|push / PR| gh[GitHub repo]
    gh --> ci[GitHub Actions<br/>hosted runners]
    ci -->|training & serving images| ghcr[(GHCR)]

    subgraph VM1 [VM1 - tracking]
        r1[Self-hosted runner VM1]
        mlflow[MLflow server :5000]
        pg[(PostgreSQL)]
        art[(Artifact volume)]
        dvcw[dvc-worker job]
        mlflow --- pg
        mlflow --- art
    end

    subgraph VM2 [VM2 - production]
        r2[Self-hosted runner VM2]
        api[serving-api :8080]
        prom[Prometheus :9090]
        graf[Grafana :3000]
        prom -->|scrape /metrics| api
        graf --> prom
    end

    r2_remote[(Cloudflare R2<br/>DVC remote)]

    ghcr --> r1
    ghcr --> r2
    r1 -->|train, register, @staging| mlflow
    r1 -->|dvc pull| r2_remote
    api -->|load model @production| mlflow
    eval[Course evaluation server] -->|POST /classify, /labels| api
    api -.->|inference + label logs<br/>pulled by rsync every 30 min| dvcw
    dvcw -->|dvc push joined data| r2_remote
```

| Component | Where | Role |
| --------- | ----- | ---- |
| GitHub + Actions | cloud | Source control, CI (lint, tests, image builds) |
| GHCR | cloud | Docker images `training` and `serving` (`:<sha>`, `:staging`, `:production`) |
| Cloudflare R2 (`s3://dvc-laia`) | cloud | DVC remote for raw, processed and joined data |
| MLflow + PostgreSQL | VM1 | Experiment tracking, artifact store, Model Registry |
| Self-hosted runner `VM1` | VM1 | Training and staging workflows |
| dvc-worker | VM1 | Cron-driven job that joins inference logs with labels and versions them |
| serving-api | VM2 | FastAPI batch inference service |
| Prometheus + Grafana | VM2 | Metrics, recording and alert rules, dashboards |
| Alertmanager + alert-webhook-logger | VM2 | Routes firing alerts by severity to the local notification channel |
| Self-hosted runner `VM2` | VM2 | Production deployment workflow |

The VMs live inside the DEI network and are not reachable from GitHub, which is why
training and deployment use self-hosted runners.

## 2. Data pipeline

Defined in `dvc.yaml`; reproduced with `uv run dvc repro`.

```
data/raw/bts_22_23.csv  (DVC-tracked, 2022-01 .. 2023-12)
  └─ preprocess      src/data/preprocess.py
       → data/processed/flights_clean.parquet   (~13.3 M flights)
  └─ build_features  src/features/build_features.py
       → data/processed/features.parquet
       → data/processed/feature_builder.joblib
```

**Preprocessing** (`src/data/preprocess.py`) reads the CSV in 250k-row chunks,
validates the required columns, drops cancelled, diverted and unlabelled flights,
and maps `ARR_DELAY_GROUP` to `ARR_DELAY_CLASS`:

| `ARR_DELAY_GROUP` | Meaning | Class |
| ----------------- | ------- | ----- |
| −2, −1, 0 | early or < 15 min late | 1 = `on_time` |
| 1 – 3 | 15 – 59 min | 2 = `moderate_delay` |
| 4 – 12 | ≥ 60 min | 3 = `severe_delay` |

`parse_flight_dates` accepts both ISO (`2022-01-03`) and raw BTS
(`1/3/2022 12:00:00 AM`) dates and raises on anything else.

**Leakage control.** The model only ever receives the 10 fields of
`serving/schemas.py::FlightRecord`, which are all known before departure:
`DAY_OF_WEEK, FL_DATE, OP_UNIQUE_CARRIER, ORIGIN, ORIGIN_CITY_NAME, DEST,
DEST_CITY_NAME, CRS_DEP_TIME, CRS_ARR_TIME, DISTANCE`. `INPUT_COLUMNS` in
`src/models/train.py` must equal this list, and a test enforces it. `DEP_DELAY_GROUP`
and `ARR_DELAY_GROUP` are never features.

## 3. Features

`FlightFeatures` (`src/features/build_features.py`) is a scikit-learn transformer and
the first step of the model pipeline, so it is fit on training data only.

| Group | Features | Learned in `fit`? |
| ----- | -------- | ----------------- |
| Departure time | `DEP_MINUTE`, `DEP_HOUR`, `DEP_SIN`, `DEP_COS` | no |
| Arrival time | `ARR_MINUTE`, `ARR_HOUR`, `ARR_SIN`, `ARR_COS` | no |
| Distance | `DISTANCE` | no |
| Calendar | `DAY_OF_WEEK`, `DAY_OF_WEEK_SIN`, `DAY_OF_WEEK_COS`, `DAY`, `DAY_SIN`, `DAY_COS`, `MONTH`, `MONTH_SIN`, `MONTH_COS` | no |
| Airport traffic | `ORIGIN_TRAFFIC`, `DEST_TRAFFIC` (share of training flights) | yes — unseen airport → 0 |
| Categoricals | `OP_UNIQUE_CARRIER`, `ORIGIN`, `DEST`, `ORIGIN_STATE`, `DEST_STATE` (integer codes, alphabetical) | yes — unseen value → −1 |

Unseen carriers and airports therefore never cause failures at inference time.
The `build_features` DVC stage also checks every date and HHMM time and stops with a
CSV report (`date_time_problems.csv`) if any are malformed.

## 4. Training and model registry

`src/models/train.py`:

1. **Load the data.** Load `flights_clean.parquet` (the 10 input columns + label as class
   name) memory-lean: one column at a time, text as categories, small number types (13.3M
   rows ≈ 0.35 GB). Add the released live flights from `data/joined/`
   (`src/data/live_data.py`; never sandbox; a flight in both sources keeps the BTS copy).
2. **Split.** `recent_holdout_split`: the newest `test_months` (3) calendar months are the
   test set, grown back month by month until they hold `min_test_rows` (100k) flights, so a
   few live labels never make up the whole gate. Nothing is shuffled. `MonthlySplit`
   (expanding-window CV by month) is available in `src/data/split.py`.
3. **Choose the rows** (`select_training_rows`; the budgets are in `params.yaml → training`).
   - The classifier learns from the **newest `max_train_rows` (1M) flights**: live flights
     first (newest first), then the newest BTS flights. A retrain after drift therefore
     learns what the API sees now.
   - The feature steps also see a **uniform sample of `history_rows` (1M) older flights**,
     so the delay history covers earlier months and last year's same month.
   - **Why:** VM1 has 4 GB of RAM and the training container 3 GB. A full run on 1M rows
     peaks at about 3.8 GB locally, 2M rows at 4.6 GB. The newest rows beat rows spread
     over the year (2023-10..12: 0.367 vs 0.358), and with the decision weights 2M rows
     didn't beat 1M (0.379 vs 0.384).
4. **Pipeline.** `FeatureUnion(FlightFeatures, DelayHistoryFeatures)` (25 + 23 features) →
   `ClassWeightedClassifier(LGBMClassifier(n_estimators=500, learning_rate=0.05,
   num_leaves=63, class_weight="balanced"))`. `DelayHistoryFeatures` adds recency-weighted,
   smoothed delay rates per airline, airport, airline + airport and hour, from months
   strictly before the flight's own month. **Decision weights** (`src/models/decision.py`):
   before the main fit, a model trained without the newest month predicts it, and per-class
   weights on the probabilities are tuned for macro-F1 on it (balanced training predicts the
   delay classes too often). 2023-10..12: macro-F1 0.367 → 0.384. Logged as
   `decision_weight_<class>`; the refit reuses them.
   **Evaluation** on the test months, predicted in chunks: macro-F1 (main metric), accuracy,
   per-class precision / recall / F1, and predicted-class shares.
5. Log to MLflow: params, data split info, metrics, classification report, confusion
   matrix, `data_md5` tag (from `dvc.lock`), `quality_gate` tag; Git commit is logged by MLflow.
6. **Quality gate:** macro-F1 ≥ `MIN_F1_MACRO` (default 0.33; always predicting
   `on_time` scores ≈ 0.29) and every class ≥ 1 % of predictions. On failure the run
   is logged but no model is registered.
7. **Refit** (default; `--no-refit` to skip): choose the rows again with the test months
   included and fit again, so the registered model's newest rows are the newest data
   (including live flights). The logged test metrics stay those of the model that never saw
   the test months.
8. Register the model (cloudpickle, `code_paths=[src]` so it loads without the repo; the
   signature uses the API's column types), then optionally set `@staging` (`--stage`) or
   `@production` (`--promote`). The row counts and windows of each step are logged
   (`n_train`, `train_months`, `n_history_extra`, `history_months`, `n_test_months`,
   `n_train_live`, `final_*`).

**Registry** (`src/models/registry.py`) uses MLflow aliases only:

- `staging` — candidate built and tested by CI/CD.
- `production` — the version the API serves. Promotion moves the alias and tags the
  version with `promoted_at` and `previous_production_version`. Rolling back is the
  same command with an older version number.

## 5. Serving

`serving/app.py` (FastAPI, port 8000 in the container, 8080 on VM2):

- **Startup:** resolve `models:/<MLFLOW_MODEL_NAME>@<MODEL_ALIAS>` to a fixed version
  and load it with `mlflow.pyfunc`. If loading fails the service stays up and `/health`
  returns 503. The training run's predicted-class shares are exported as a reference gauge.
- **`POST /classify`:** validates with Pydantic (`extra` fields ignored; HHMM and date
  checks; 422 on invalid input), predicts, maps outputs to label strings, preserves order.
  Body: `request_id`, `mode` (`live` | `sandbox`, default `live`), `instances`.
- **`POST /labels`:** stores delayed ground truth (`request_id`, `labels`, optional
  `outcomes`); returns 500 if it cannot persist so the sender retries.
- **`GET /health`**, **`GET /metrics`**.

**Logs written per request** (logging failures never break `/classify`):

| Log | Writer | Location | Granularity | Used by |
| --- | ------ | -------- | ----------- | ------- |
| `requests-YYYY-MM-DD.jsonl` | `serving/request_log.py` | `REQUEST_LOG_DIR` (named volume `request_logs` on VM2) | one line per flight | drift detection, `src/monitoring/evaluation.py` |
| `active.jsonl` | `log_inference` (background task) | `INFERENCE_LOG_DIR` (bind mount of `INFERENCE_DATA_DIR`, default `serving/data/inference`) | one line per batch | VM1 ingest (`join_and_stage.py`) |
| `active_labels.jsonl` | `/labels` | `INFERENCE_LOG_DIR` | one line per label request | VM1 ingest |

**Prometheus metrics:** `flight_delay_predictions_total{predicted_class,mode}`,
`flight_delay_model_ready`, `flight_delay_prediction_reference_share{predicted_class}`,
plus HTTP request count / latency histograms from `prometheus-fastapi-instrumentator`.

## 6. CI/CD

Workflow 2 follows workflow 1 through `workflow_run`. Workflows 3 and 4 are dispatched by the previous stage with
`workflow_dispatch`, and receive the commit as an input. Each later stage checks out the exact commit the earlier
one built.

`workflow_run` runs are listed under the default branch (`dev`) in the Actions UI, even when they build `main`.
The branch actually built is in their `SOURCE_BRANCH` / `SOURCE_SHA` env.

| # | Workflow | Runner | Steps | Result |
| - | -------- | ------ | ----- | ------ |
| 1 | Continuous Integration | GitHub-hosted | Ruff check + format check → pytest → build/push `training` and `serving` images (`:<sha>`, push skipped on PRs) | Tested images in GHCR |
| 2 | Continuous Delivery | VM1 | Copy VM1's committed `data/joined.dvc` pointer; run training container (`dvc pull` of `flights_clean.parquet` + `data/joined`, no `dvc repro` → `train --stage`, row budget from `params.yaml`, `--memory=3g`); start serving with `MODEL_ALIAS=staging`; `/health` + sandbox `/classify` | New model `@staging`, image `serving:staging` |
| 3 | Continuous Staging | VM1 | Start serving `:<sha>` against `@staging`; health + inference checks; on `main` only: `registry --from-alias staging` | Model `@production` (main only) |
| 4 | Continuous Deployment | VM2 (main only) | Tag `serving:<sha>` as `:production`; check `INFERENCE_DATA_DIR`; `docker compose pull/up` of the API, `monitoring-jobs`, exporter, alert webhook, Alertmanager, Prometheus and Grafana; recreate the API (new `@production`); restart Prometheus/Alertmanager/Grafana (rules and provisioning); `/health` + sandbox `/classify` check | Production stack updated |

Concurrency groups (`vm1-staging`, `vm2-production`) prevent overlapping runs on
the same VM. `dev` exercises stages 1–3 without touching production. Hosts, crons and operational checks:
[`operations.md`](operations.md).

### Continuous training (workflow 5)

`5_continuous_training.yml` retrains the model and replaces production only if the new
model is not worse on months production never saw (see the rule below). It runs on VM1, in the `training` image, and starts in two ways:

- by hand (`workflow_dispatch`, with a `reason` input);
- from an alert: when `FeatureDriftDetected`, `ModelF1DropVsReference` or `SubgroupF1Gap`
  fires, `src/monitoring/alert_webhook.py` on VM2 calls the same `workflow_dispatch` on
  `main` (`RETRAIN_REF`), with `reason="alert: <alertnames> (<time>)"`. It doesn't use
  `repository_dispatch`, because that always runs on the repository's default branch, which
  is `dev`, where promotion is skipped. The webhook needs `RETRAIN_DISPATCH_TOKEN`, a
  fine-grained token for this repository with *Actions: read and write*, and
  `GITHUB_REPOSITORY`. Workflow 4 provides both when it deploys: the token comes from the
  repository secret `RETRAIN_DISPATCH_TOKEN`, and the runner sets `GITHUB_REPOSITORY`.
  They can't come from VM2's `.env`, because compose runs from the runner's checkout,
  which doesn't contain that git-ignored file. An unset secret switches the trigger off.
  At most one run is started per `RETRAIN_COOLDOWN_SECONDS` (default 6 h). The time of the
  last one is kept in `alerts_log/last_retrain_dispatch`. The cooldown is there because the
  drift and F1 gauges stay set until the next round, and Alertmanager repeats warnings
  every 12 h. `RETRAIN_ALERTS` changes the alert list.

Steps:
1. Train with `--stage` on all the data. The absolute quality gate in `train.py` still
   applies.
2. Read the new version number from the training output (`STAGED_VERSION`).
3. Compare that version with `@production`.
4. If the new model wins, **smoke-test** it in the serving image that workflow 4 will deploy
   (`serving:<sha>`), on VM1 port 8081:
   - `/health` must report exactly `STAGED_VERSION`. The container loads `@staging`, which
     this run set; workflows 2 and 3 share its concurrency group, so they can't move it
     meanwhile.
   - `/classify` gets two `sandbox` flights, one with a carrier and airports the model has
     never seen, and must return one label per flight.

   The comparison scores the model with sklearn directly. So only this step catches failures
   that appear only in serving, such as a model signature the API's requests don't match.
   It runs on `dev` too, which never promotes.
5. If the smoke test passes and the ref is `main`, promote that exact version
   (`registry <version>`) and dispatch workflow 4. Workflow 4 recreates `serving-api`,
   because the API loads `@production` only at startup. When the model doesn't win or the
   smoke test fails, `@production` isn't touched and the new version just stays `@staging`.

Steps run with `bash -eo pipefail` (`defaults.run.shell: bash`), so a failed training run
fails the job even though its output is piped through `tee`. The job also fails if training
reports no new version. The comparison and the promotion never go through the `@staging`
alias, because workflow 2 on `dev` may have moved it.

The comparison is `python -m src.models.compare --challenger-version <N> --champion-alias production`.
Exit code 0 = the new model wins (also when there is no `@production` yet), 1 = keep the current
one, anything else = error. The last line it prints goes into the job summary, and the decision
is saved as `compare_*` tags on the new version.

The rule has to work around the refit (§4): the registered model was refit on the test months,
so it can't be scored on them fairly. Instead:

- **Challenger:** judged by the predictions of its **pre-refit** model. `train.py` logs the test
  window (the 10 API fields, `y_true`, `y_pred`) as `comparison/test_window.parquet`.
- **Champion:** scored on the same flights, but only in months **after its `final_train_months`**
  (older runs: their `train_months` / `test_months`). Both models are scored on exactly those
  flights.
- **Win:** at least **2 000** such flights, macro-F1 **no more than 0.01 lower** than the
  champion's (`--margin -0.01`), and the worst airline / origin subgroup macro-F1 (groups with
  ≥ 200 flights) no more than **0.02** lower than the champion's.
- **No new months** (fewer than 2 000 such flights): if both runs logged a test window over the
  **same months**, compare those windows instead. Each holds a pre-refit model's predictions
  with the same data cutoff, so it is like for like; this is how a code change is judged. The
  challenger needs macro-F1 **≥ champion + 0.005** (`--same-window-margin`; a data update alone
  moves it ~0.004) and the same subgroup check, so a retrain on the same data can't win by
  noise. Different months or no champion window keep the champion.

The rule is **non-inferiority**, not "must be better". The pre-refit model never saw the test
window, which is the newest months. After a new round, it has learned from *less* recent data
than the champion: for example, up to 2023-10 against the champion's 2023-12, when judged on
the round's flights. A strict "+0.01" would then almost never let a retrain through. The gain
expected from retraining comes from the refit on those newest months, and no later labelled
data exists to measure it yet. So the comparison only guards against a model that is worse.

The minimums come from noise. Macro-F1 on 100 flights varies by about ±0.05, larger than the
margin, while 2 000 flights bring that down to about ±0.01. The worst of ~300 airports with
30 flights each would veto at random.

All thresholds are CLI flags: `--min-samples`, `--margin`, `--max-subgroup-drop` (negative
switches the subgroup check off) and `--min-subgroup-samples`.

The champion is scored in a separate `python -I` process, run outside the repository
(`predict_isolated`), through pyfunc like the API.
- **Why:** a registered model is a cloudpickle that refers to classes in `src`, and MLflow's
  `code_paths` copy of `src` only wins when no other `src` is importable.
- **What went wrong in-process:** the comparison has already imported today's `src`, so an
  older champion was rebuilt with today's classes and failed. On the first real run, v5
  failed with "'FlightFeatures' object has no attribute 'encoder_'".

Both containers (training, comparison) run with `--memory=3g`; the job has `timeout-minutes: 60`.

**Live data in training (workflows 2 and 5).** VM1's ingest cron commits `data/joined.dvc` only
in VM1's own clone. So both workflows first run
`infrastructure/vm1_tracking/scripts/fetch_joined_pointer.sh`, which copies that clone's
**committed** pointer (`vars.VM1_REPO_DIR`) into the checkout. The training container then
pulls exactly that version from R2 (`dvc pull data/joined`, strict) and `train.py` adds the
live flights.

Workflow 5's summary shows the number of live rows in the new model, and warns when it is 0.
Without live data, a retrain sees the same months as the champion, and the comparison keeps the
champion. Details in [`dvc_live.md`](dvc_live.md).

## 7. Delayed labels and data ingestion (VM2 → VM1)

Detailed in [`dvc_live.md`](dvc_live.md).

1. **VM2 hourly cron** (`vm2_setup.sh`): rotates `active.jsonl` / `active_labels.jsonl`
   into `ready/batch_<ts>.jsonl` / `ready/labels_<ts>.jsonl` (via `.tmp` rename).
2. **VM1 cron every 30 min** (`dvc_setup.sh`): `rsync --remove-source-files` from VM2
   `ready/` into `staging/` over SSH (VM1 → VM2 only).
3. **VM1 cron at :05/:35** runs `ingest.sh` in the `dvc-worker` container:
   `join_and_stage.py` joins predictions and labels on `request_id`; live rows →
   `data/joined/`, sandbox → `data/sandbox/`, unmatched → `data/pending/`, length
   mismatches quarantined. Then `dvc add data/joined`, `dvc push`, and a local Git commit
   of the pointer file.

## 8. Monitoring and drift detection

| Signal | Source | Where it shows up |
| ------ | ------ | ----------------- |
| API health, throughput, latency, 5xx | instrumentator + `flight_delay_model_ready` | Grafana dashboard 1 |
| Predicted-class mix vs training reference | `flight_delay_predictions_total`, reference gauge; recording rules in `prometheus/rules.yml` compute 15 min shares and a prediction PSI (≥ 30 predictions) | Grafana dashboard 1 |
| Input feature drift | `src/monitoring/drift_detection.py`: PSI + JS on `OP_UNIQUE_CARRIER`, `ORIGIN`, `DEST`; KS on `DISTANCE`, `CRS_DEP_TIME`, `CRS_ARR_TIME`; live rows only | `monitoring-jobs` writes `drift.json` every 15 min (last 7 days of logs); exporter → Grafana dashboard 2 |
| Model performance per round | `src/monitoring/evaluation.py`: joins per-flight request logs with the live `/labels` on `(request_id, row_index)` (`delayed_labels.py`, `--live-labels`), or with a labels file on `FL_DATE, OP_UNIQUE_CARRIER, ORIGIN, DEST, CRS_DEP_TIME` (`--labels`, backtests); one MLflow run per model version in `production_monitoring`; `label_coverage` flags broken joins | `monitoring-jobs` scores yesterday's live labels once a day; MLflow; `rounds/round_<id>.json` → exporter → Grafana dashboard 3 (`flight_model_*`) |
| Subgroup performance | `compute_subgroup_metrics` in `evaluation.py`: Macro-F1, accuracy, macro recall and per-class recall per airline (`OP_UNIQUE_CARRIER`) and origin airport (`ORIGIN`), only for groups with at least `--min-subgroup-samples` (default 200, as in `compare.py`) scored flights | `subgroups` list per model in the `--output-metrics` JSON (keys `group_type` / `group_value` match the Prometheus labels); `subgroups_round_<id>.json` artifact plus `subgroup_<type>_f1_macro_min` / `_count` in MLflow; exporter → dashboard 3 (`flight_subgroup_*`) |

### Offline monitoring on VM2

```
request_logs ─► monitoring-jobs (drift every 15 min) ──────► monitoring_data:/drift.json ─┐
POST /labels ─► request_logs/labels-<day>.jsonl ─► monitoring-jobs                          │
                (evaluation of yesterday, once a day) ──────► monitoring_data:/rounds/ ────┤
                                                              monitoring-exporter :9101 ◄──┘ ◄── Prometheus ◄── Grafana 2 & 3
```

- `monitoring-jobs`, `monitoring-exporter` and `alert-webhook-logger` run the same image as `serving-api`, and workflow 4 deploys them (and restarts Prometheus, Alertmanager and Grafana to load rule, routing and provisioning changes).
  They share the named volume `monitoring_data`. It's a named volume rather than a bind mount because the
  runner's checkout (`git clean -ffdx`) would delete git-ignored files under `data/`.
- **Reading the request logs** (about 150 MB a day, mostly sandbox) goes through
  `src/monitoring/request_logs.py`:
  - the lines are streamed, and sandbox lines are dropped before they are parsed;
  - only the fields a job needs are kept, and the DataFrame is built column by column;
  - drift keeps 7 columns of the live rows. Evaluation (`--labels`) keeps the live rows.
    `--live-labels` keeps only the labelled requests.
- **Retention:**
  - on each pass, `monitoring-jobs` first gzips the days older than
    `REQUEST_LOG_COMPRESS_AFTER_DAYS` (default 8, above the 7-day drift window and the label
    lookback) in place, as `requests-<day>.jsonl.gz`. Every reader accepts both forms;
  - `REQUEST_LOG_DELETE_AFTER_DAYS` (default 0 = never) deletes old days for good;
  - today's file, which the API appends to, is never touched. So `monitoring-jobs` mounts
    `request_logs` read-write.
- `src/monitoring/exporter.py` re-reads the files on every scrape and holds no state. If a file is missing or broken,
  `flight_monitoring_source_up{source="drift"|"evaluation"}` drops to 0. The "Monitoring Pipeline Freshness"
  row on dashboards 2 and 3 shows that value, plus the age of the last drift run and evaluation.
- Only the newest round file (by `evaluated_at`) is exported. Prometheus keeps the earlier rounds as history, so its retention is raised from the 15-day default to `PROMETHEUS_RETENTION_TIME` (default `1y`). The round JSON files and MLflow runs remain the long-term record.
- None of this is versioned with DVC. The DVC pipeline (§7, [`dvc_live.md`](dvc_live.md)) only uses the
  batch logs and `/labels`. Monitoring results live in the `monitoring_data` volume and in MLflow, and
  training never reads them.
- To try it locally, run the VM2 compose on your machine, send real flights from `flights_clean.parquet`
  to `/classify` with `mode="live"`, and score them with their true `ARR_DELAY_CLASS` as a round. Don't do
  this against VM2: live test traffic would distort production monitoring.

**One-time setup** (reference sample for drift; the job retries every interval until it exists):

```bash
# where data/processed/flights_clean.parquet exists (locally or VM1)
uv run python -m src.monitoring.drift_detection --save-reference-sample reference_sample.parquet
# on VM2
docker cp reference_sample.parquet flight-delay-monitoring-jobs:/data/monitoring/reference_sample.parquet
```

**Daily rounds from the live labels** (automatic). `POST /labels` writes its batch log for VM1
(`active_labels.jsonl`, unchanged) and also a copy, `labels-<UTC day>.jsonl` (`request_id`, `mode`,
`labels`), next to the request logs in `REQUEST_LOG_DIR`. On every 15-min pass, after drift,
`monitoring-jobs`:
1. takes each of the last `EVAL_CATCHUP_DAYS` finished UTC days (default 7), **oldest first**, as a
   round, `round_id` = the date. It skips a day if `monitoring_data:/rounds_done/<day>` exists or
   there is no `labels-<day>.jsonl`. So a day missed at midnight (container down, MLflow down all
   day) is still scored on a later pass;
2. asks the API's `/health` for the serving `model_version`. Only flights that version served are
   scored, so a round never judges (and alerts on) a retired model. If the API doesn't answer, it
   scores every version;
3. runs `evaluation --live-labels /data/request_logs --date <day>`:
   - `delayed_labels.py` drops sandbox labels and keeps a request's last post;
   - it **streams** the request logs from 7 days (`--lookback-days`) before the first label and
     keeps only the labelled requests' live rows, so memory stays small;
   - it matches each label to its prediction on `(request_id, row_index)` and scores it with
     `evaluate_joined_round`. Subgroups need `EVAL_MIN_SUBGROUP_SAMPLES` flights (default 200,
     like `compare.py`);
4. writes `rounds/round_<day>.json` and the marker `rounds_done/<day>` (also when no label was
   live). A failed day leaves no marker, and the pass **stops there**: it and the later days are
   retried on the next pass. The exporter shows the round evaluated last, so an older day must
   never be scored after a newer one (it would bring back a stale round). A day that keeps
   failing holds the later ones back until it leaves the window, loudly in `docker logs`.

Labels that arrive more than a day late (on a day already scored) count in the round of the day
they arrived.

**Backfill** (labels from before this change, or a lost day): the batch logs have the same fields,
so score a file directly. Run it in a memory-capped throwaway container, not next to the API:

```bash
docker run --rm --memory=1500m --network vm2_production_mlops_network \
  -e MLFLOW_TRACKING_URI -e GIT_PYTHON_REFRESH=quiet \
  -v vm2_production_request_logs:/data/request_logs:ro \
  -v vm2_production_monitoring_data:/data/monitoring \
  -v "$PWD/serving/data/inference/ready:/labels:ro" \
  <serving image> python -m src.monitoring.evaluation --round-id backfill-1 \
  --live-labels /labels/labels_<stamp>.jsonl --log-dir /data/request_logs \
  --output-metrics /data/monitoring/rounds/round_backfill-1.json
```

VM1 `data/joined/` files work the same way after a `dvc pull`. `--lookback-days` widens the window
if the predictions are older than a week.

**Per round from a labels file** (backtests: flights you sent yourself with their known class):

```bash
docker exec flight-delay-monitoring-jobs mkdir -p /data/monitoring/labels  # docker cp needs it
docker cp labels_round3.csv flight-delay-monitoring-jobs:/data/monitoring/labels/
docker exec flight-delay-monitoring-jobs python -m src.monitoring.evaluation --round-id 3 \
  --labels /data/monitoring/labels/labels_round3.csv --log-dir /data/request_logs \
  --output-metrics /data/monitoring/rounds/round_3.json
```

`--labels` streams every request log but keeps only the live rows. That's about 400 k flights
after the first 11 days on VM2, so run it in a memory-capped throwaway container as above rather
than with `docker exec`.

A new round can fire the performance alerts at once, and with them alert-triggered retraining
(see `improvements.md`).

### Alerting

```
Prometheus (prometheus/alerts.yml, evaluated every 15 s)
  └─► Alertmanager :9093 (alertmanager/alertmanager.yml: group, route by severity, inhibit)
        └─► alert-webhook-logger :9102/alerts ─► `docker logs flight-delay-alert-webhook`
                                               └► alerts_log volume: alerts.jsonl
Grafana ─► Alertmanager datasource (Alerting > Alert rules / Silences)
```

**Strategy.** Alerts fire on symptoms that need a human decision, not on every metric
that moves. There are two severities:

- **critical**: users are affected now (API down, no model, errors), or the model is below
  the training quality gate. Sent within 10 s and repeated every hour.
- **warning**: data or model health is degrading (drift, an F1 drop, a subgroup gap, a
  stale monitoring job). Someone should review it within a day. Sent after 1 min and
  repeated every 12 h, because round and drift gauges stay set until the next run.

Every rule has a `component` label (`serving`, `drift`, `performance`, `monitoring`) and
`summary` / `description` / `action` annotations, so each notification says what to do.
Alertmanager groups notifications by `alertname` + `component`. Inhibition stops
consequences from paging on top of their cause: `ServingApiDown` silences `ModelNotReady`
and `HighServerErrorRate`, `MonitoringExporterDown` silences `DriftJobStale`, and
`ModelF1BelowQualityGate` silences `ModelF1DropVsReference` for the same version. Sandbox
traffic never feeds an alert: the PSI alert only reads `mode="live"`, and drift and
evaluation already drop sandbox rows.

| Alert | Condition | For | Severity | Why this threshold |
| ----- | --------- | --- | -------- | ------------------ |
| `ServingApiDown` | `up{job="serving-api"} == 0` | 2m | critical | 8 missed scrapes, so a restart blip doesn't page |
| `ModelNotReady` | `flight_delay_model_ready == 0` | 2m | critical | `/classify` returns 503; 2 min is longer than the container `start_period` and the model load |
| `HighServerErrorRate` | 5xx share of non-`/metrics` requests over 5 min > 5 %, with at least 0.1 req/s | 5m | critical | 1 in 20 failing batches breaks the evaluation client; the minimum rate stops 1 failure out of 2 requests from paging |
| `PredictionDistributionShift` | live prediction PSI (recording rule, 15 min window, ≥ 30 predictions) > 0.2 | 15m | warning | PSI > 0.2 is the usual "major shift" cut-off, and it matches `DEFAULT_PSI_THRESHOLD` in `drift_detection.py` |
| `FeatureDriftDetected` | `max by (feature) (flight_feature_drifted) == 1` | 30m | warning | The drift job runs every 15 min, so the feature has to drift in consecutive runs; one alert per feature, not per test |
| `ModelF1DropVsReference` | reference test macro-F1 − round macro-F1 > 0.05, with ≥ 2000 labelled flights, serving version only | 0 | warning | At 2000 flights macro-F1 noise is about ±0.01 (`compare.DEFAULT_MIN_SAMPLES`), so a 5-point drop is real; at 100 it was ±0.05, the size of the threshold. Round metrics change only once per round, so `for` adds nothing |
| `ModelF1BelowQualityGate` | round macro-F1 < 0.33, with ≥ 2000 labelled flights, serving version only | 0 | critical | The same floor as `MIN_F1_MACRO`, which every model has to pass in training. Below it, roll back or retrain |
| `SubgroupF1Gap` | airline/origin macro-F1 more than 0.15 below the overall macro-F1, for groups with ≥ 200 flights (`flight_subgroup_n_samples`), serving version only | 0 | warning | Fairness: a carrier or airport that is served much worse than average. A relative gap stays meaningful as overall F1 moves. The 200-flight floor (as in `compare.py`) is in the rule too, so a round run with a lower `--min-subgroup-samples` can't fire it: on 8 Dec, round 1 fired it for 13 small airports with 30+ flights |
| `LowLabelCoverage` | `flight_model_label_coverage < 0.8`, serving version only | 0 | warning | If under 80 % of released labels join to a logged prediction, the round's metrics aren't representative (logging or join bug) |
| `DriftJobStale` | last drift run > 45 min ago, or `drift.json` missing/unreadable | 10m | warning | 3 missed 15-min runs means drift monitoring is blind |
| `MonitoringExporterDown` | `up{job="monitoring-exporter"} == 0` | 5m | warning | Without the exporter, every drift and performance alert silently stops |

The reference for `ModelF1DropVsReference` is `flight_delay_model_reference_f1_macro{model_version}`.
`serving-api` sets it from the loaded model's training run metric `test_f1_macro`, next to the
reference prediction shares.

**Serving version only.** `serving-api` also exports `flight_delay_model_info{model_version} 1` for
the version it serves. Every round-based rule joins on it (`and on(model_version) …`):
- a round for a retired version stays on dashboard 3, but it can't retrain the current model or
  ask for its rollback;
- on 8 Dec, round 1 scored v5 while v20 was serving, and its `SubgroupF1Gap` started workflow 5.

After a deploy, the old container's series goes stale within 5 minutes.

**Demonstration and tests.** `prometheus/tests/alerts_test.yml` feeds synthetic series to
each rule with promtool. It checks that the alert fires above its threshold (after its `for`)
and stays silent just below it. It also checks that sandbox traffic, low traffic and small
rounds don't fire. The `alert-rules` job in workflow 1 runs it with `promtool check rules`,
`amtool check-config` and an `amtool config routes test` per severity. `tests/test_alerts.py`
checks that every metric an alert reads is actually produced (by the exporter, the API or a
recording rule) and that every alert has a promtool test. Run the tests locally with:

```bash
docker run --rm -v "$PWD/infrastructure/vm2_production/prometheus:/prom" -w /prom \
  --entrypoint promtool prom/prometheus:v3.16.0 test rules tests/alerts_test.yml
```

To see a notification on a running stack without touching live traffic, send a test alert:
`docker exec alertmanager amtool --alertmanager.url=http://localhost:9093 alert add alertname=Test severity=warning component=monitoring`.
Then `docker logs flight-delay-alert-webhook` shows it.

## 9. Configuration reference

| Variable | Used by | Default / example |
| -------- | ------- | ----------------- |
| `MLFLOW_TRACKING_URI` | training, serving, registry, evaluation | local `./mlflow.db` if unset; `http://<VM1_IP>:5000` |
| `MLFLOW_EXPERIMENT_NAME` | training | `flight-delay-baseline` |
| `MLFLOW_MODEL_NAME` | training, serving, registry | `flight_delay_model` |
| `MODEL_ALIAS` | serving | `production` (`staging` in CI) |
| `MIN_F1_MACRO` | training quality gate | `0.33` |
| `REQUEST_LOG_DIR` | serving, evaluation | `request_logs` locally, `/data/request_logs` in the container |
| `MONITORING_DIR` | exporter | `data/monitoring` locally, `/data/monitoring` (volume `monitoring_data`) on VM2 |
| `EXPORTER_PORT` | exporter | `9101` |
| `ALERT_LOG_DIR` / `ALERT_WEBHOOK_PORT` | alert-webhook-logger | `data/alerts` locally, `/data/alerts` (volume `alerts_log`) on VM2 / `9102` |
| `DRIFT_INTERVAL_SECONDS` / `DRIFT_WINDOW_DAYS` | `monitoring-jobs` (VM2 compose) | `900` / `7` |
| `INFERENCE_LOG_DIR` | serving | `/app/data/inference` |
| `INFERENCE_DATA_DIR` | VM2 compose (from `vars.INFERENCE_DATA_DIR` in workflow 4) | host folder for the API's batch logs, watched by the rotation cron; absolute in CD (default `../../serving/data/inference`) |
| `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` | training container, dvc-worker | DVC R2 credentials |
| `IMAGE_REPOSITORY` | VM2 compose | `ghcr.io/<owner>/flight-delay-mlops/serving` |
| `GF_SECURITY_ADMIN_USER` / `_PASSWORD` | Grafana | required |
| `POSTGRES_USER` / `_PASSWORD` / `_DB`, `MLFLOW_PORT` | VM1 compose | see `infrastructure/vm1_tracking/.env.example` |

# Technical Report — Flight Delay Severity Prediction

**Course:** Advanced Artificial Intelligence Laboratory 2026–2027
**Team:** Pastel de Data

---

## Table of Contents

1. [Dataset and Preprocessing](#1-dataset-and-preprocessing)
2. [Model Architecture and Training Strategy](#2-model-architecture-and-training-strategy)
3. [MLOps Pipeline Design and Implementation](#3-mlops-pipeline-design-and-implementation)
4. [Monitoring and Drift Detection](#4-monitoring-and-drift-detection)
5. [Results and Reflections](#5-results-and-reflections)

Every decision below is stated together with the reason for it. Where a number is
quoted, it was measured on this project's data; where a choice rests on reasoning
alone, the report says so.

---

## 1. Dataset and Preprocessing

### 1.1 Source data

The training data is the U.S. Bureau of Transportation Statistics (BTS) *On-Time
Performance* export for **January 2022 – December 2023**, a single CSV
(`data/raw/bts_22_23.csv`, 1.5 GB, **13,577,024 flights**), versioned with DVC.

| Property | Value |
|---|---|
| Flights after cleaning | 13,275,415 |
| Removed (cancelled, diverted, no arrival delay) | 301,609 (2.2 %) |
| Airlines | 17 |
| Origin airports | 372 |
| `on_time` / `moderate_delay` / `severe_delay` | 79.2 % / 13.9 % / 6.9 % |

The class mix is almost identical in both years (2022: 78.9 / 14.1 / 7.0 %; 2023:
79.4 / 13.7 / 6.9 %), but it moves strongly **within** a year: the share of delayed
flights ranges from 13.6 % (November 2023) to 28.6 % (July 2023). Two design
decisions follow from this seasonality: the test window covers three months rather
than one (§2.3.3), and the classifier is trained on the most recent flights (§2.6).

### 1.2 Target definition

The prediction target is built from `ARR_DELAY_GROUP`, the BTS arrival delay in
15-minute bands (`src/data/preprocess.py`, `DELAY_CLASS_BY_GROUP`):

| `ARR_DELAY_GROUP` | Arrival delay | Class |
|---|---|---|
| −2, −1, 0 | early, or less than 15 min late | `on_time` |
| 1, 2, 3 | 15 – 59 min | `moderate_delay` |
| 4 … 12 | 60 min or more | `severe_delay` |

The bands match the class boundaries of the project specification exactly, so no
threshold had to be chosen. The group code is used rather than the raw `ARR_DELAY`
minutes because it is already the official BTS binning, and it avoids
off-by-one decisions at 15 and 60 minutes.

### 1.3 Preprocessing steps

`preprocess.py` turns the raw CSV into `data/processed/flights_clean.parquet`:

1. **Chunked reading (250 000 rows at a time).** The full CSV does not fit in the
   VMs' 4 GB of RAM as a pandas frame, so it is streamed and each chunk is written
   to the Parquet file as soon as it is cleaned.
2. **Schema check on the first chunk** (`validate_raw_columns`). A renamed or
   missing BTS column stops the pipeline immediately with the list of missing
   columns, instead of producing a silently wrong dataset.
3. **Filtering** (`filter_valid_flights`). Cancelled and diverted flights, and flights
   without an arrival delay group, are dropped: they have no arrival delay, so they
   have no ground truth. Keeping them under any label would teach the model something
   that is not in the target definition.
4. **Date parsing** (`parse_flight_dates`). Both the raw BTS format
   (`1/3/2022 12:00:00 AM`) and ISO (`2022-01-03`, what the API receives) are
   accepted; anything else raises. A date that could not be parsed would otherwise
   become `NaT` and then a `NaN` calendar feature without anyone noticing.
5. **Code normalisation.** Airline, airport and state codes are stripped, upper-cased,
   and empty strings become missing values, so `" jfk"` and `"JFK"` are the same
   airport in training and in serving.
6. **Chronological sort** (`sort_parquet_by_date`, stable merge sort). Every split
   in the project is by calendar month (§2.3), and a sorted file makes the
   month boundaries cheap to find and the splits reproducible.
7. **Parquet output.** Columnar, typed and compressed: 148 MB instead of 1.5 GB, and
   the training code can read one column at a time (§2.6).

### 1.4 Leakage control

The model may only use information known **before the scheduled departure**. It
therefore only ever receives the 10 fields that the API receives
(`serving/schemas.py::FlightRecord`, `INPUT_COLUMNS` in `train.py`, enforced by a test):

```
DAY_OF_WEEK, FL_DATE, OP_UNIQUE_CARRIER, ORIGIN, ORIGIN_CITY_NAME,
DEST, DEST_CITY_NAME, CRS_DEP_TIME, CRS_ARR_TIME, DISTANCE
```

`DEP_DELAY*` and `ARR_DELAY*` are kept in the clean file (the label and the analysis
stage need them), but `assert_no_leaks` in `build_features.py` fails the pipeline if
any column starting with either prefix reaches a feature matrix. Restricting training
to the API fields also guarantees that training and serving build features from the
same inputs.

### 1.5 Data pipeline and versioning (DVC)

```
data/raw/bts_22_23.csv            (DVC-tracked)
  └─ preprocess      → data/processed/flights_clean.parquet
       └─ build_features → data/processed/features.parquet
                           data/processed/feature_builder.joblib
data/joined/                      (live flights with released labels, DVC-tracked)
```

- **Why DVC.** The data is far too large for git, but every model must be traceable
  to the exact data it was trained on. `dvc.lock` records the hash of every stage's
  inputs and outputs; the training run copies the hash of `flights_clean.parquet`
  into MLflow (`data_md5` tag), and the hash of the live files (`live_data_md5`).
- **Remote: Cloudflare R2** (`s3://dvc-laia`). Both VMs and every developer reach it,
  unlike a folder on one VM.
- **`build_features` is an analysis stage.** Besides the model's features it computes
  "current state" features (delays at the origin in the last 60 / 240 minutes). The
  served model cannot use them: the API only receives the 10 schedule fields, never
  the live delays of other flights. The stage also checks every date and HHMM time and
  stops with a `date_time_problems.csv` report when one is malformed.
- **Stages are rebuilt on a developer machine, never on VM1.** `build_features`
  needs about 9 GB of RAM (measured: 8.9 GB before the latest feature change, 9.4 GB
  after); VM1 has 4 GB. Whoever changes a stage runs `dvc repro && dvc push` and
  commits `dvc.lock`. CI fails a pull request whose `dvc.lock` doesn't match the
  stage code or parameters (`.github/scripts/check_dvc_lock.py`), so a stale lock is
  caught in seconds instead of crashing a training run on VM1 (§3.4).

### 1.6 Live data

Flights sent to the deployed API, and the labels released for them later, are
collected on VM2, joined on `request_id` on VM1, and versioned in `data/joined/`
(§3.6). Requests sent with `mode="sandbox"` (tests, smoke checks) are written to a
separate folder and **never** used for training, thresholds or monitoring: they are
synthetic or repeated flights and would bias both the model and its evaluation.

---

## 2. Model Architecture and Training Strategy

### 2.1 Problem framing

Each flight is assigned to one of three classes (§1.2). With 79 % of flights
`on_time`, a model that ignores the imbalance converges to predicting `on_time`
almost always, which scores about **0.29 macro-F1** (on-time F1 ≈ 0.87, the other two
≈ 0, averaged over three classes). Two constraints shape every choice in this
section: **no post-departure information** may be used (§1.4), and the metric is
**macro-F1**, which weighs the three classes equally regardless of frequency.

### 2.2 Pipeline overview

```
10 API fields
  └─ FeatureUnion
       ├─ FlightFeatures          25 features (time, calendar, distance, traffic, codes)
       └─ DelayHistoryFeatures    23 features (recency-weighted delay rates + gap)
  └─ ClassWeightedClassifier
       └─ LGBMClassifier          → probabilities × tuned class weights → label
```

Everything, including the learned feature steps, is one scikit-learn `Pipeline`.
That is what MLflow stores and what the API loads, so the transformation applied in
serving is exactly the one fitted in training: there is no second implementation
of the features to keep in sync.

### 2.3 Validation strategy

#### 2.3.1 Chronological splits only

The API always predicts flights that are newer than anything the model was trained
on. A random split would let the model learn, for instance, from November while
being tested on October, and leak future seasonal patterns into the score. All splits
are therefore **by calendar month**, never random.

#### 2.3.2 `MonthlySplit` — expanding-window cross-validation

`src/data/split.py` provides `MonthlySplit`, a scikit-learn-compatible splitter for
model exploration. With `n_splits=3, val_months=1`:

```
Fold 1:  train Jan–Feb  |  validate Mar
Fold 2:  train Jan–Mar  |  validate Apr
Fold 3:  train Jan–Apr  |  validate May
```

Every fold validates on months after its training months, which is how the model is
used in production.

#### 2.3.3 `recent_holdout_split` — the test split of every training run

The newest `test_months` (3) months are held out as the test set, and the window grows
back one month at a time until it holds at least `min_test_rows` (100 000) flights.

- **Three months, not one.** The delayed share moves from 14 % to 29 % between months
  (§1.1). December alone (holidays, winter weather) is the hardest month of the year;
  a single-month score would swing with the weather more than with the model.
- **The minimum row count** exists because the newest months can be live months with
  only a few hundred labels. A quality gate decided on a few hundred flights would be
  mostly noise (macro-F1 on 100 flights varies by about ±0.05).

### 2.4 Feature engineering

#### 2.4.1 `FlightFeatures` (25 features)

| Group | Features | Learned in `fit` |
|---|---|---|
| Departure time | `DEP_MINUTE`, `DEP_HOUR`, `DEP_SIN`, `DEP_COS` | no |
| Arrival time | `ARR_MINUTE`, `ARR_HOUR`, `ARR_SIN`, `ARR_COS` | no |
| Day of week | `DAY_OF_WEEK`, `DAY_OF_WEEK_SIN`, `DAY_OF_WEEK_COS` | no |
| Day of month | `DAY`, `DAY_SIN`, `DAY_COS` | no |
| Month | `MONTH`, `MONTH_SIN`, `MONTH_COS` | no |
| Distance | `DISTANCE` | no |
| Airport traffic | `ORIGIN_TRAFFIC`, `DEST_TRAFFIC` | yes |
| Category codes | `OP_UNIQUE_CARRIER`, `ORIGIN`, `DEST`, `ORIGIN_STATE`, `DEST_STATE` | yes |

Justification, group by group:

- **Times as minutes since midnight plus sine and cosine.** The HHMM integer `2359` and
  `0001` are 2 358 apart as numbers but two minutes apart in time. Minutes since
  midnight remove the HHMM gaps (no times 1060–1099), and the sine/cosine pair makes
  the scale circular, so late-night and early-morning flights are neighbours. The hour
  is kept as well, because delays accumulate in steps over the day (the first wave of
  the morning departs on time, the evening inherits every earlier delay), and a tree
  splits on an hour directly.
- **Arrival time** has its own signal: the destination's congestion depends on when the
  flight *arrives*, and the API provides the scheduled arrival, so it costs nothing.
- **Day of week** captures the weekly traffic cycle (Friday and Sunday peaks). The field
  was already in every API request but was not used before.
- **Day of month and month** capture holidays and the seasonal weather cycle; the
  circular encoding keeps December next to January.
- **Distance** separates short regional hops from long-haul flights, which recover
  delays differently. Scheduled duration is not used: departure and arrival times are
  in local time, so their difference is wrong across time zones.
- **Airport traffic** (share of training flights per airport) tells hubs (ATL, ORD) from
  regional airports with one number instead of 372 one-hot columns. An airport unseen
  in training gets 0.
- **Category codes** (`OrdinalEncoder`, unknown → −1). A new airline or airport in a
  future round gets code −1 instead of an exception: the API must answer every
  request. Integer codes rather than one-hot keep the feature matrix small; the
  history features below carry the per-airline and per-airport delay information in
  a form the trees can use directly.

#### 2.4.2 `DelayHistoryFeatures` (23 features)

This transformer answers: *how often were this airline, airport, or combination late
in the months before this flight?* For each of 11 keys it computes two smoothed rates,
`HIST_DELAYED_<KEY>` (share of flights 15+ min late) and `HIST_SEVERE_<KEY>` (60+ min),
plus one `HIST_GAP_MONTHS` feature: 11 × 2 + 1 = 23.

Recent keys, weighted by `half_life_months = 6`:

| Key | Columns | Why |
|---|---|---|
| `CARRIER` | airline | overall reliability of the airline |
| `ORIGIN` | origin airport | congestion and operations at departure |
| `DEST` | destination airport | congestion at arrival |
| `CARRIER_ORIGIN` | airline + origin | an airline's performance at a specific hub |
| `CARRIER_DEST` | airline + destination | an airline's performance into a specific airport |
| `ORIGIN_HOUR` | origin + departure hour | departure congestion by time of day |
| `DEST_HOUR` | destination + arrival hour | arrival congestion by time of day |
| `CARRIER_HOUR` | airline + departure hour | how an airline's delays build up over its day |

Seasonal keys, weighted by `seasonal_half_life_months = 12`: `CARRIER_MONTH`,
`ORIGIN_MONTH`, `DEST_MONTH` (the same calendar month of past years: winter storms in
Chicago, summer thunderstorms in Florida).

**Removed keys: `ROUTE`, `CARRIER_ROUTE`, `FLIGHT`.** These three keys combine origin
and destination (and airline, and scheduled minute). With 372 airports, routes number
in the thousands and scheduled flights in the hundreds of thousands, so most keys have
only a handful of flights per month. After smoothing (below) such a rate is almost the
global prior: it adds a column that varies mostly by noise. The information they
could add is largely already in `ORIGIN`, `DEST`, `CARRIER_ORIGIN` and `CARRIER_DEST`.
Removing them also cuts 6 features and the per-key bookkeeping in memory, which
matters on VM1. This was a judgement call: the removal was not tested on its own,
and the version that introduced it scored within noise of the previous one (§5.1).

**Recency weighting.** A past month `k` counts `0.5^((m − k) / half_life)` for a flight
in month `m`. With a 6-month half-life, last month counts twice as much as half a year
ago, so an airline that changed its operations is reflected within months, while one
bad month doesn't dominate. The seasonal keys use 12 months, because only one month
per year contributes to them.

**Lag against leakage.** A flight in month `m` only sees months `≤ m − lag_months`
(`lag_months = 1`). It never sees labels of its own month: at prediction time those
outcomes do not exist yet.

**Smoothing.** `rate = (delayed + A × prior) / (n + A)` with `A = 20` pseudo-flights.
A key with 3 flights and 2 delays would otherwise claim a 67 % delay rate; smoothing
pulls rare keys towards the global rate in proportion to how little is known about
them.

**`HIST_GAP_MONTHS`.** A model trained up to December 2023 and served in 2024 sees
history that is several months old. This feature tells the model how old the newest
visible history is, so it can learn to trust stale history less. Continuous training
on released live labels (§3.5) closes the gap.

### 2.5 Classifier: LightGBM

**Why gradient-boosted trees.** The features are a mix of codes, rates, cyclic encodings
and counts on very different scales, with interactions (an airport is congested at
some hours only). Gradient-boosted trees handle mixed scales without normalisation,
learn interactions by themselves, and are the standard strong baseline for tabular
data of this size.

**Why `LGBMClassifier` over scikit-learn's `HistGradientBoostingClassifier`** (used
before):

1. **Native missing values.** A new airline has no history, so its history features are
   `NaN`; LightGBM learns at every split which side missing values go to, without an
   imputation step.
2. **Leaf-wise growth with histogram binning.** It reaches a given training loss with
   fewer trees and less memory than level-wise growth, which matters inside a 3 GB
   training container.
3. **Same serving path.** It implements the scikit-learn API, so the `Pipeline`, MLflow
   logging and the API did not change.

The switch was made together with the feature changes above, so its effect was not
measured on its own; the combined change scored within noise of the previous model
on the same test months (§5.1). The justification is the engineering one above, not a
measured gain.

**Hyperparameters**

```python
n_estimators  = 500
learning_rate = 0.05
num_leaves    = 63
class_weight  = "balanced"
random_state  = 42
```

- `learning_rate = 0.05` with `500` trees: a smaller step with more trees generalises
  better than few large steps, at a training cost (about 3 minutes locally) that fits
  the CI budget.
- `num_leaves = 63`: enough leaves to express interactions between airport, hour and
  history, while each leaf still averages thousands of the 1M training flights.
- A more regularised configuration (31 leaves, `min_child_samples = 1000`, row and
  column subsampling, L2 penalty) was tried and did not improve macro-F1, so the simpler
  setting was kept.
- `class_weight = "balanced"`: see §2.7.

### 2.6 Training data selection

VM1 has 4 GB of RAM shared with MLflow and PostgreSQL, and the training container is
limited to 3 GB (`--memory=3g`), so that a training run that needs more is killed
instead of the tracking server. The 13.3M flights cannot all be used. `select_training_rows`
(`src/models/train.py`) uses two budgets from `params.yaml → training`:

| Parameter | Value | Used for |
|---|---|---|
| `max_train_rows` | 1 000 000 | the rows the classifier learns from |
| `history_rows` | 1 000 000 | extra older rows, only to fit the feature steps |

- **The classifier learns from the newest 1M flights**, live flights first (newest
  first), then the newest BTS flights. After a distribution shift, the model learns
  from what the API sees now.
- **The feature steps also see 1M older flights**, sampled uniformly, so the delay
  history reaches back over previous months and the same month of last year (the
  seasonal keys need at least one earlier winter and summer).
- **Memory.** The training data is read one column at a time, with text as categories
  and small integer types (13.3M rows ≈ 0.35 GB instead of 1.8 GB). Measured on a
  development machine (macOS, which counts resident memory differently from the
  container limit), a full training run peaks at about 3.8 GB with 1M rows and 4.6 GB
  with 2M; the 1M-row run completes inside VM1's 3 GB container (workflows 2 and 5).
  The memory numbers are used to compare settings, not as exact container figures.

**Measured alternatives** (same features and classifier, tested on October–December
2023, trained on data before it):

| Classifier rows | Macro-F1 |
|---|---|
| **Newest 1M** (chosen) | **0.367** |
| 1M sampled uniformly over the last 12 months | 0.358 |
| 2M sampled uniformly over the last 12 months | 0.358 |
| Newest 2M | 0.377 |

Recent rows beat rows spread over the year, even though the spread sample covers every
season: the seasonal information is already in the history features, and recent
flights reflect the current airline schedules and airport conditions. The newest 2M
rows score higher without the decision weights, but once the weights are tuned (§2.7)
1M rows reach 0.384 and 2M rows 0.379, at 0.8 GB more peak memory (4.6 GB against
3.8 GB). 1M is therefore kept.

### 2.7 Class imbalance and the decision rule

**Training: `class_weight = "balanced"`.** Each class contributes equally to the loss,
whatever its frequency. Without it, the gradient is dominated by the 79 % `on_time`
class: a model trained without class weights scored 0.315 macro-F1 on
October–December 2023, against 0.367 with them.

**Prediction: tuned class weights** (`src/models/decision.py`). Balanced training has a
side effect: the model behaves as if every class were a third of the flights, so it
predicts the delay classes far more often than they happen, and every wrong delay
prediction costs `on_time` precision. The fix is applied to the probabilities, not to
the training:

```
predicted class = argmax( P(class) × weight(class) )
weight(on_time) = 1,  weight(moderate), weight(severe) ∈ {0.30, 0.35, …, 1.50}
```

1. Before the main fit, a model is trained **without the newest month** of the
   classifier's rows (features and classifier both).
2. It predicts that month, and the two weights that maximise macro-F1 on it are found by
   a grid search (625 combinations; each is scored from a 3 × 3 confusion matrix).
3. The main model is trained on all rows, and the weights are stored in the model
   (`ClassWeightedClassifier`). The refit (§2.9) reuses them.

- **Why the newest month.** It is the closest available stand-in for the next months
  the model will serve, and the model that predicts it has not trained on it.
- **Why not tune on the test months.** The test months must stay unseen by every choice
  made in training; otherwise the reported score would be optimistic.
- **Why weights and not thresholds.** With three classes there is no single threshold.
  Multiplying the probabilities is the multi-class equivalent and keeps the model's
  ranking of classes intact.
- **Cost.** One extra fit per training run. Peak memory does not change.

**Measured effect** (October–December 2023, newest 1M rows): macro-F1 **0.367 → 0.384**.
On VM1, with the live data, on November 2023 – February 2024: **0.3677 → 0.3774**
(versions 24 and 27 in MLflow). The tuned weights were around 0.7 for
`moderate_delay` and 0.45–0.6 for `severe_delay`.

**Trade-off.** The model now predicts the delay classes less often. Macro-F1 and
precision rise, but recall averaged over the classes falls (0.411 → 0.383 on VM1's test
months): fewer delays are caught, and fewer on-time flights are wrongly flagged. Macro-F1
is the metric of the assignment, so the weights optimise it; a user who mainly wants to
catch delays would prefer weights closer to 1.

### 2.8 Quality gate

A model is only registered if its test-window predictions pass:

| Check | Threshold | Why |
|---|---|---|
| `test_f1_macro` | ≥ 0.33 (`MIN_F1_MACRO`) | always predicting `on_time` scores ≈ 0.29; 0.33 rules out a degenerate model with a margin |
| `test_pred_share_<class>` | ≥ 1 % for every class | a model can pass 0.33 while never predicting one class; the API must be able to output all three |

On failure, training raises `QualityGateError`, the run is logged with
`quality_gate = failed`, and nothing is registered: the API keeps the current model.

The gate is **absolute**: it guards against a broken model, not against a model that is
worse than the one in production. That second check is the champion–challenger
comparison (§2.12).

### 2.9 Refit after the gate

After the gate passes, the rows are selected again **with the test months included** and
the pipeline is refit, with the same decision weights. That refit model is the one that
is registered and served.

- **Why.** The test months are the newest labelled flights, the closest to what the API
  will see, and the recency-first selection (§2.6) shows how much recent data matters.
  Serving a model that has not learned from them would waste the most relevant data.
- **Honesty of the score.** The logged test metrics stay those of the model that never saw
  the test months. The pre-refit predictions are saved as
  `comparison/test_window.parquet` for the champion–challenger comparison.

### 2.10 Experiment tracking (MLflow)

Every training run logs to the MLflow server on VM1:

- **Parameters:** classifier hyperparameters; history parameters; row budgets and actual
  counts (`n_train`, `n_history_extra`, `n_test`, `n_train_live`); the month ranges
  (`train_months`, `history_months`, `test_months`, `final_train_months`); the decision
  weights (`decision_weight_<class>`) and the month they were tuned on.
- **Metrics:** `test_f1_macro`, `test_accuracy`, per-class precision / recall / F1 and
  predicted share, and `decision_tune_f1_macro`.
- **Artifacts:** `classification_report.txt`, `confusion_matrix.csv`,
  `comparison/test_window.parquet`, and the fitted pipeline as a registered model.
- **Tags:** `data_md5` and `live_data_md5` (which data), `quality_gate`, and MLflow's git
  commit (which code).

Each model version can therefore be traced to its code, data, parameters and scores.
The model is saved with `cloudpickle` and `code_paths=[src]`, so it loads on any machine,
including the serving image, without the repository.

### 2.11 Model registry and promotion

The registry uses MLflow **aliases**:

```
@staging     the candidate built and tested by CI/CD
@production  the version the API serves
(no alias)   older or rejected versions, kept for rollback
```

Promotion moves the alias and tags the version with `promoted_at` and
`previous_production_version`. The API resolves `@production` to a fixed version number
at startup. A rollback is one command (`python -m src.models.registry <version>`) and a
redeploy.

### 2.12 Champion–challenger comparison

When continuous training produces a new version, it must earn `@production`
(`src/models/compare.py`). The difficulty is the refit: the new model (challenger) was
refit on every labelled month, so there is no labelled data it has not seen.

**Rule 1 — new months.** The challenger is judged by its **pre-refit** predictions on its
test window. The current model (champion) is scored on the same flights, restricted to
months after its own newest training month. The challenger wins if:

- there are at least **2 000** such flights (macro-F1 on 100 flights varies by ±0.05; on
  2 000 by about ±0.01);
- its macro-F1 is at least the champion's **− 0.01**;
- for every airline and origin airport with at least 200 flights, its worst subgroup
  macro-F1 is no more than **0.02** below the champion's.

The margin is negative (non-inferiority) on purpose: the challenger's pre-refit model has
learned from *less* recent data than the champion it is compared to, so it can rarely be
strictly better on those months. What retraining adds is the refit on the newest months;
this rule only prevents a worse model from being promoted.

**Rule 2 — same test months.** When there are no flights newer than the champion's
training data, rule 1 cannot decide; before this rule, every retrain was rejected for that
reason. If both versions logged a test window over the **same months**, each window holds
the predictions of a pre-refit model trained with the same data cutoff, so comparing them
is like for like. This is how a change of code or features is judged. Here the challenger
must be **clearly better: macro-F1 ≥ champion + 0.005** (a data update alone moved scores
by about 0.004), with the same subgroup check. A retrain on unchanged data scores the same
and cannot pass by noise. Different months, or a champion without a test window, keep the
champion.

**Isolation of the champion.** The champion is scored in a separate `python -I` process,
outside the repository, through MLflow's pyfunc like the API. A registered model refers to
the classes in `src`, and MLflow's saved copy of `src` is only used when no other `src` can
be imported; in-process, an older champion was rebuilt with today's classes and failed
(`'FlightFeatures' object has no attribute 'encoder_'`).

Every decision and its scores are saved as `compare_*` tags on the challenger version.

---

## 3. MLOps Pipeline Design and Implementation

### 3.1 Infrastructure

| Component | Where | Role |
|---|---|---|
| GitHub + Actions | cloud | source control, CI (lint, tests, image builds) |
| GHCR | cloud | Docker images `training` and `serving`, tagged by commit SHA |
| Cloudflare R2 | cloud | DVC remote |
| MLflow + PostgreSQL | VM1 | experiment tracking, artifact store, model registry |
| Self-hosted runner `VM1` | VM1 | training, staging and continuous-training workflows |
| dvc-worker (cron) | VM1 | joins live predictions with labels, versions them with DVC |
| serving-api | VM2 | FastAPI inference service |
| Prometheus, Grafana, Alertmanager | VM2 | metrics, dashboards, alerts |
| Self-hosted runner `VM2` | VM2 | production deployment |

Both VMs run Debian 12 with 2 vCPUs, 4 GB of RAM and a 19 GB disk, inside the DEI
network.

- **Self-hosted runners.** The VMs are not reachable from GitHub, so a GitHub-hosted runner
  could neither reach MLflow nor deploy to VM2. A runner on each VM pulls jobs instead.
- **VM1 for tracking and training, VM2 for serving.** Training is memory-heavy; keeping it
  off VM2 means a training run can never starve the production API.
- **PostgreSQL behind MLflow** rather than a SQLite file: concurrent writes from training,
  comparison and monitoring are safe, and the registry survives container restarts.

### 3.2 Reproducibility

| What | How |
|---|---|
| Code | git; every image and every MLflow run carries the commit SHA |
| Dependencies | `uv.lock` (exact versions), installed with `uv sync --frozen` in CI and in both images |
| Environment | Docker images built once in CI and reused unchanged by every later stage |
| Data | DVC (`dvc.lock` hashes), `data_md5` / `live_data_md5` tags in MLflow |
| Parameters | `params.yaml` (features, history, training budgets), logged to MLflow |
| Randomness | fixed seeds (`random_state = 42`) for sampling and the classifier |

### 3.3 Containers

- **`training` image:** Python 3.14, the locked dependencies and DVC. The repository is
  mounted at run time; the entrypoint pulls the data and trains (§3.4). It runs as the
  runner's user, with `--memory=3g`.
- **`serving` image:** the FastAPI app (`serving/app.py`). At startup it resolves
  `models:/flight_delay_model@<MODEL_ALIAS>` to a version and loads it; if loading fails the
  service stays up and `/health` returns 503, so the orchestration sees "not ready" rather
  than a crash loop. The same image runs the monitoring jobs, exporter and alert webhook
  on VM2, so they share the feature and evaluation code with the API.

### 3.4 Training container: what VM1 downloads

`training/entrypoint.sh` pulls **only the data `train.py` reads**:
`data/processed/flights_clean.parquet` (150 MB) and `data/joined` (the live data), and
then trains. It never runs `dvc repro`.

- **Why.** The earlier entrypoint ran a full `dvc pull` and `dvc repro`: about 4 GB of
  data per run (raw CSV, processed files and a second copy in the DVC cache), and, whenever
  `dvc.lock` was stale, a `build_features` rebuild needing ~9 GB of RAM, which the 3 GB
  container killed (exit code 137). Training never reads the raw CSV or
  `features.parquet`.
- **Hard links.** `cache.type hardlink,copy` keeps each file on disk once instead of twice
  (cache and workspace). A run now needs about 200 MB of data on disk.
- **Strict live-data pull.** `dvc pull data/joined` has no `--allow-missing`: a pointer
  whose data is not on R2 fails the run instead of silently training without live data.

### 3.5 CI/CD workflows

| # | Workflow | Runner | Steps | Result |
|---|---|---|---|---|
| 1 | Continuous Integration | GitHub-hosted | Ruff lint + format; `dvc.lock` check; pytest (323 tests); Prometheus/Alertmanager rule tests; build and push `training` and `serving` images (`:<sha>`; not on pull requests) | tested images in GHCR |
| 2 | Continuous Delivery | VM1 | fetch the live-data pointer; train in the container with `--stage`; start the serving image against `@staging`; `/health` and a sandbox `/classify` | new version `@staging` |
| 3 | Continuous Staging | VM1 (`dev`, `main`) | serving image against `@staging`; health and inference checks; on `main` only, promote `@staging` to `@production` | `@production` (main) |
| 4 | Continuous Deployment | VM2 (`main` only) | `docker compose` pull and up of the API and the monitoring stack; recreate the API; health and sandbox inference checks | production updated |
| 5 | Continuous Training | VM1 | retrain; compare with `@production` (§2.12); smoke-test the new version in the serving image; on `main`, promote and trigger workflow 4 | retrained model in production if it wins |

Design decisions:

- **Images are built once, in CI, and tagged with the commit SHA.** Every later stage pulls
  `:<sha>`, so the code that was tested is the code that is deployed. Pull-request runs
  build the images (to test the Dockerfiles) but do not push them: unmerged code never
  becomes a deployable image.
- **Stages are chained with `workflow_dispatch` carrying the SHA**, not `workflow_run` alone,
  so each stage checks out exactly the commit the previous one built, even if new commits
  arrived meanwhile.
- **Only `main` changes production.** `dev` runs stages 1–3 for real, without promoting
  anything: a full rehearsal of the chain without risk.
- **Concurrency groups** (`vm1-staging`, `vm2-production`) prevent two runs from using the
  same VM, its ports or the `@staging` alias at the same time.
- **Sandbox requests in every smoke test**, so test traffic never reaches monitoring or the
  training data.
- **Workflow 5 tests the new model in the serving image** before promoting it. The
  comparison scores the model with scikit-learn directly, which cannot catch problems that
  only show in serving (for example a model signature the API's requests do not match).
  The test also sends a flight with an unknown airline and unknown airports, which must
  get a label, not an error.
- **`bash -eo pipefail`** for workflow 5 steps, so a failing training run piped through
  `tee` still fails the job.
- **Disk hygiene.** Each run pulls images tagged with a new SHA; without cleanup they
  filled VM1's 19 GB disk (the runner then crashed while writing its own log). Workflows
  2–5 end with `docker image prune -a --filter until=24h`, which keeps any image a
  container still uses.
- **`dvc.lock` check in CI** (§1.5): fails a pull request in under a second when a DVC
  stage's code or parameters changed without the lock being rebuilt and pushed.

### 3.6 Live data ingestion (VM2 → VM1)

1. `/classify` writes each batch to `active.jsonl`, and `/labels` writes released labels to
   `active_labels.jsonl` (VM2).
2. An hourly cron on VM2 rotates them into `ready/` with an atomic rename, so a file is
   never read half-written.
3. A cron on VM1 pulls `ready/` every 30 minutes with `rsync --remove-source-files` (VM1
   initiates; VM2 needs no access to VM1).
4. `join_and_stage.py` joins predictions and labels on `request_id`: live rows go to
   `data/joined/`, sandbox rows to `data/sandbox/`, unmatched rows wait in
   `data/pending/` (labels can arrive days later), and batches whose lengths don't match
   are quarantined.
5. `dvc add` + `dvc push`, then a commit of the pointer in VM1's clone. Workflows 2 and 5
   copy that **committed** pointer into their checkout: the commit only happens after a
   successful push, so the pointer always refers to data that exists on R2.

### 3.7 Testing

323 automated tests run in CI on every push and pull request, covering preprocessing, the
features (including leakage checks), the split, training and the quality gate, the
decision weights, the comparison rules, the API, monitoring, alert rules, and the
structure of the workflows themselves (for example that the training container pulls
only the data training reads). Alert rules have their own promtool unit tests.
Pre-commit runs Ruff before every commit.

---

## 4. Monitoring and Drift Detection

### 4.1 What is monitored

| Signal | Source | Where |
|---|---|---|
| API health, throughput, latency, errors | FastAPI instrumentator, `flight_delay_model_ready` | Grafana dashboard 1 |
| Predicted-class mix vs training | prediction counters and the training run's predicted shares; PSI over 15-minute windows | Grafana dashboard 1 |
| Input drift | `drift_detection.py` every 15 minutes over the last 7 days of live requests | Grafana dashboard 2 |
| Performance per round | `evaluation.py`: logged predictions joined with released labels | MLflow `production_monitoring`, Grafana dashboard 3 |
| Subgroup performance | macro-F1 per airline and origin airport (≥ 30 flights) | MLflow, Grafana dashboard 3 |

Three levels are watched on purpose: **is the service up**, **has the input changed**
(available immediately, without labels), and **is the model still right** (only once labels
are released). Drift is an early warning; performance is the confirmation.

### 4.2 Input drift

Drift is measured on the **raw API fields**, not on the engineered features: they are what
the outside world sends, so a change there is meaningful on its own, and the reference is
simple to rebuild (a 10 000-flight sample of the training data).

| Feature type | Features | Tests | Drift if |
|---|---|---|---|
| Categorical | `OP_UNIQUE_CARRIER`, `ORIGIN`, `DEST` | PSI (top 25 categories + `OTHER`) and Jensen–Shannon divergence | PSI ≥ 0.2, or JS ≥ 0.1 (each test flags drift on its own) |
| Numerical | `DISTANCE`, `CRS_DEP_TIME`, `CRS_ARR_TIME` | Kolmogorov–Smirnov | p < 0.05 **and** statistic ≥ 0.1 |

- **PSI ≥ 0.2** is the common "significant shift" threshold.
- **Top 25 categories + `OTHER`** for PSI: with 372 airports, most have so few requests in a
  window that their shares are noise; grouping the tail keeps the index stable.
- **KS needs both conditions.** With thousands of requests, the p-value alone flags
  differences too small to matter; the statistic threshold requires the distributions to
  differ by at least 10 percentage points somewhere.
- **Only `mode="live"` requests** are used; sandbox traffic is excluded everywhere.

### 4.3 Performance monitoring

When labels for a round are released, `evaluation.py` joins them with the logged
predictions and computes macro-F1, accuracy and per-class metrics, logged as one MLflow run
per model version. `label_coverage` (share of labels that matched a logged prediction)
flags a broken join, because metrics computed on a fraction of the round would be
misleading. Subgroup metrics per airline and origin airport show whether some carriers or
airports are served much worse than the average.

### 4.4 Alerting

Alerts are routed by Prometheus → Alertmanager → a webhook that logs them on VM2. They fire
on **symptoms that need a decision**, not on every metric that moves.

| Alert | Fires when | Severity | Why this threshold |
|---|---|---|---|
| `ServingApiDown` | API not scraped for 2 min | critical | 8 missed scrapes: a restart does not page |
| `ModelNotReady` | model not loaded for 2 min | critical | longer than a normal model load |
| `HighServerErrorRate` | > 5 % 5xx over 5 min, ≥ 0.1 req/s | critical | 1 in 20 failing batches breaks the client; the minimum rate avoids paging on 1 of 2 requests |
| `PredictionDistributionShift` | live prediction PSI > 0.2 for 15 min | warning | same PSI threshold as input drift |
| `FeatureDriftDetected` | a feature drifts for 30 min | warning | two consecutive 15-minute runs |
| `ModelF1DropVsReference` | round macro-F1 > 0.05 below the training test score, ≥ 100 labels | warning | beyond round-to-round noise at 100+ labels |
| `ModelF1BelowQualityGate` | round macro-F1 < 0.33, ≥ 100 labels | critical | the same floor every model must pass in training |
| `SubgroupF1Gap` | an airline or airport 0.15 below overall macro-F1 | warning | fairness; a relative gap stays meaningful as overall F1 moves |
| `LowLabelCoverage` | < 80 % of labels joined | warning | the round's metrics are not representative |
| `DriftJobStale` / `MonitoringExporterDown` | drift job late / exporter down | warning | otherwise monitoring would be silently blind |

Critical alerts are repeated every hour, warnings every 12 hours (drift and round gauges
stay set until the next run). Inhibition rules stop consequences from paging on top of
their cause (an API that is down also has no model loaded).

### 4.5 Alert-triggered retraining

`FeatureDriftDetected`, `ModelF1DropVsReference` and `SubgroupF1Gap` dispatch workflow 5 on
`main` through the GitHub API, with the alert names as the reason. At most one retrain is
started per 6 hours (`RETRAIN_COOLDOWN_SECONDS`), because the gauges that fire these alerts
stay set until the next round and would otherwise start a retrain at every repeat. The new
model replaces production only if it wins the comparison (§2.12) and passes the serving
smoke test.

---

## 5. Results and Reflections

### 5.1 Model results

Registered versions on the same test months (November 2023 – February 2024, live data
included), from MLflow:

| Version | Change | Macro-F1 | Accuracy |
|---|---|---|---|
| v20 (production) | HistGradientBoosting, 14 history keys | 0.3687 | 0.633 |
| v22–v23 | same code, more live data | 0.3645 | 0.624 |
| v24–v25 | LightGBM, 8+3 history keys, arrival and weekday features | 0.3677 | 0.625 |
| v27–v29 | + tuned decision weights | **0.3774** | — |

For reference, always predicting `on_time` scores about 0.29, and the quality gate is 0.33.

- The decision weights give the only clear gain (+0.010 on VM1's test months, +0.017 on
  October–December 2023 without live data).
- The feature and classifier change of v24 is within the noise between data versions
  (v22 → v20 differ by 0.004 with the same code).
- Continuous training compared v29 with v20 on the same test months (rule 2, §2.12):
  0.3774 against 0.3687, so the challenger won.

### 5.2 Honest assessment

Macro-F1 around 0.38 is modest in absolute terms. The model only knows the **schedule**:
airline, airports, times and date. The largest causes of delay on a given day (weather,
earlier delays of the same aircraft, airport congestion right now) are not in the API's
input. The analysis stage computes such "current state" features (§1.5), but they cannot
be served. Within that limit, the history features and the decision rule extract most of
what the schedule tells.

### 5.3 Challenges and how they were solved

| Challenge | What happened | Solution |
|---|---|---|
| **4 GB of RAM** | The full dataset needs ~11 GB in pandas; MLflow and PostgreSQL share VM1 | Column-by-column loading with small types; 1M newest + 1M history rows; `--memory=3g` container |
| **Out-of-memory in training** | A feature change without an updated `dvc.lock` made VM1 rebuild `build_features` (~9 GB) → exit 137 | The container pulls only what training reads and never runs `dvc repro`; CI fails a stale `dvc.lock` |
| **Full disk on VM1** | Images tagged per commit accumulated until the runner could not write its log | Image pruning at the end of workflows 2–5; ~200 MB of data per run instead of ~4 GB |
| **Comparing a refit model** | The registered model has seen every labelled month | Judge the challenger by its pre-refit predictions (rule 1) |
| **Retraining could never win** | With no flights newer than the champion's data, every retrain was rejected | Same-test-months comparison with a stricter +0.005 margin (rule 2) |
| **Old champions failed to load** | In-process scoring rebuilt old models with today's classes | Score the champion in an isolated `python -I` process with its own code |
| **Images missing for branch runs** | Pull-request CI runs do not push images, so later stages found no `:<sha>` image | Run workflow 1 manually (`workflow_dispatch`) before testing later stages on a branch |
| **Live data not in the runner's checkout** | The data pointer is committed only in VM1's clone | `fetch_joined_pointer.sh` copies the committed pointer; strict pull |
| **Test traffic polluting monitoring** | Smoke tests send real-looking flights | `mode="sandbox"`, excluded from training, drift and evaluation |

### 5.4 Lessons learned

- **Measure before deciding.** The intuitive choice (rows spread over the whole year to
  cover every season) was worse than the newest rows; the decision rule, a few lines of
  code, gave more than a new classifier and new features together.
- **Resource limits are design inputs.** Most of the pipeline's structure (row budgets,
  pull-only training, memory limits, image pruning) comes from 4 GB of RAM and a 19 GB
  disk, and failures came from forgetting them.
- **Every check needs a fair baseline.** The comparison rules exist because a refit model
  cannot be scored on data it has seen; getting that right took two iterations.
- **Fail early and loudly.** A stale `dvc.lock` now fails CI in a second instead of a
  training run on VM1; schema, date and leakage checks stop the pipeline with a reason.

### 5.5 Known limitations and future work

- **Workflow 3 does not compare with production.** On `main` it promotes `@staging` after
  health and inference checks only; the absolute quality gate is the only score check on
  that path. Adding the same comparison as workflow 5 would close the gap.
- **`/labels` has no authentication**; wrong labels would reach the versioned training data.
- **Rounds are built from live labels by hand** before the evaluation job scores them.
- **Features of the current state** (recent delays at the origin airport) would likely be
  the largest improvement, but need a source of live delays at serving time.

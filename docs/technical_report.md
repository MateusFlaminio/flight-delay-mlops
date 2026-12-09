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

---

## 2. Model Architecture and Training Strategy

### 2.1 Problem Framing

The task is a three-class classification problem. Each flight must be assigned to one of:

| Label | Definition |
|---|---|
| `on_time` | Arrival delay below 15 minutes |
| `moderate_delay` | Arrival delay of at least 15 and less than 60 minutes |
| `severe_delay` | Arrival delay of 60 minutes or more |

The class distribution is highly imbalanced: approximately 79% of flights in the 2022–2023 training corpus are `on_time`, roughly 13% are `moderate_delay`, and around 8% are `severe_delay`. A model that ignores this imbalance will converge to predicting `on_time` almost exclusively, which achieves approximately 0.29 macro-F1 (on-time F1 ≈ 0.87, the other two classes ≈ 0, average = 0.87 / 3). Every architectural and training decision described in this section is made in service of two hard constraints: **no post-departure data may be used** (the prediction must be made before the flight departs), and **the evaluation metric used to compare candidate models was macro-F1**, which weights all three classes equally regardless of frequency.

---

### 2.2 Target Encoding

The raw BTS dataset provides `ARR_DELAY_GROUP`, an integer code for the delay range in 15-minute bands. The preprocessing step (`src/data/preprocess.py`) maps this to the three target classes as follows:

```
ARR_DELAY_GROUP -2, -1, 0  →  on_time      (early or less than 15 min late)
ARR_DELAY_GROUP  1,  2,  3  →  moderate_delay
ARR_DELAY_GROUP  4 .. 12    →  severe_delay
```

This mapping was chosen to match the boundary definitions in the project specification exactly. Flights that are cancelled, diverted, or have no recorded arrival delay are dropped entirely (`filter_valid_flights` in `preprocess.py`), because they carry no ground truth and their inclusion would add noise to both training and evaluation.

---

### 2.3 Validation Strategy

#### 2.3.1 Why chronological splitting is mandatory

The evaluation server sends flights from future time periods that the model has never seen. Shuffling the data before splitting would let the model see, for instance, November flights while predicting October flights, which inflates validation scores by leaking future seasonal patterns. All splits are therefore **strictly chronological**: the boundary is always a calendar month, never a random cut.

#### 2.3.2 `MonthlySplit` — expanding-window cross-validation

For hyperparameter exploration, `src/data/split.py` provides `MonthlySplit`, a scikit-learn-compatible splitter that implements an expanding-window cross-validation by calendar month. With `n_splits=3` and `val_months=1`:

```
Fold 1:  train Jan–Feb  |  val Mar
Fold 2:  train Jan–Mar  |  val Apr
Fold 3:  train Jan–Apr  |  val May
```

Each fold trains on every month before its validation window. The validation set is always in the future relative to the training set, which mirrors the production setup. This splitter yields positional indices compatible with `cross_val_score`.

#### 2.3.3 `recent_holdout_split` — the production test split

For the final training run, `recent_holdout_split` holds out the **newest `test_months` months** (default: 3) as the test set. The window grows backwards by one month at a time until it contains at least `min_test_rows` flights (default: 100 000). This guard exists because the most recent months are live rounds with only a few hundred labelled flights; a quality gate on a few hundred rows is dominated by noise. The split returns `(train_set, test_set, actual_n_test_months)` so callers know how far back the window reached.

The 3-month default is a deliberate choice over a single hold-out month: December alone is the hardest month of the year (holiday travel, weather) and would produce a highly variable score. Three months gives a steadier macro-F1 estimate across seasonal variation.

---

### 2.4 Feature Engineering

The model receives exactly the 10 BTS columns that are known before scheduled departure:

```
DAY_OF_WEEK, FL_DATE, OP_UNIQUE_CARRIER, ORIGIN, ORIGIN_CITY_NAME,
DEST, DEST_CITY_NAME, CRS_DEP_TIME, CRS_ARR_TIME, DISTANCE
```

No post-departure signal is ever used. `src/features/build_features.py` enforces this with `assert_no_leaks`, which fails the pipeline if any column whose name starts with `DEP_DELAY` or `ARR_DELAY` appears in the feature matrix.

The scikit-learn `Pipeline` uses a `FeatureUnion` of two transformers:

#### 2.4.1 `FlightFeatures`

A `BaseEstimator` / `TransformerMixin` that produces 17 numeric features:

**Temporal features**
- `DEP_MINUTE`, `DEP_HOUR` — the scheduled departure converted to minutes since midnight and the integer hour.
- `DEP_SIN`, `DEP_COS` — sine and cosine of `DEP_MINUTE / (24 × 60)`. A linear encoding assigns a distance of 23 to 23:00 and 00:00, which are only one hour apart. The sine–cosine pair makes the topology circular, so the model treats late-night and early-morning flights correctly.
- `DAY` (day of month), `DAY_SIN`, `DAY_COS` — same circular treatment for the day of month.
- `MONTH`, `MONTH_SIN`, `MONTH_COS` — circular encoding of the calendar month. This captures annual seasonality (winter storms, summer thunderstorms) without imposing a linear distance between December and January.

**Distance**
- `DISTANCE` — flight distance in miles. Long-haul routes tend to accumulate delay differently from short hops, and the model can learn route-level patterns from ORIGIN × DEST combinations.

**Airport traffic shares**
- `ORIGIN_TRAFFIC`, `DEST_TRAFFIC` — the proportion of training flights departing from or arriving at each airport. Learned in `fit` from the training split only. Busy hub airports (ATL, ORD, LAX) differ structurally from regional airports; this feature allows the model to learn that distinction without one-hot encoding 350+ airports.

**Categorical codes**
- `OP_UNIQUE_CARRIER`, `ORIGIN`, `DEST`, `ORIGIN_STATE`, `DEST_STATE` — encoded with scikit-learn's `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)`. Unseen airlines or airports at inference time (new entrants, new routes) receive code `-1` instead of raising an exception, which is a hard requirement since future evaluation rounds may introduce carriers or airports absent from the 2022–2023 training data.

The encoder is fitted on the training split only, so test-set categories that happen to appear in the training split are always correctly encoded.

#### 2.4.2 `DelayHistoryFeatures`

A transformer that answers the question: *how often has this airline, airport, or route been late in the months before this flight?* It produces 29 features.

**Keys**

For 14 grouping keys, the transformer computes two smoothed rates: `HIST_DELAYED_<KEY>` (share of flights arriving 15+ min late) and `HIST_SEVERE_<KEY>` (share arriving 60+ min late).

Recent keys (weighted by `half_life_months = 6`):

| Key | Columns used |
|---|---|
| `CARRIER` | airline |
| `ORIGIN` | origin airport |
| `DEST` | destination airport |
| `ROUTE` | origin + destination |
| `CARRIER_ORIGIN` | airline + origin |
| `CARRIER_DEST` | airline + destination |
| `CARRIER_ROUTE` | airline + origin + destination |
| `FLIGHT` | airline + origin + destination + scheduled departure minute |
| `ORIGIN_HOUR` | origin + departure hour |
| `DEST_HOUR` | destination + arrival hour |
| `CARRIER_HOUR` | airline + departure hour |

Seasonal keys (weighted by `seasonal_half_life_months = 12`):

| Key | Columns used |
|---|---|
| `CARRIER_MONTH` | airline + calendar month |
| `ORIGIN_MONTH` | origin + calendar month |
| `DEST_MONTH` | destination + calendar month |

**Recency weighting**

A past month `k` is weighted by `0.5^((m - k) / half_life)` relative to a query at month `m`. With `half_life_months = 6`, a month six months ago counts half as much as last month. This makes the history adapt faster to recent performance changes (e.g. an airline that improved operations after a troubled period).

**Lag to prevent leakage**

A flight in month `m` is only allowed to see months `≤ m − lag_months` (default `lag = 1`). It never sees its own month's labels nor the weather of its own day, which would constitute a data leak.

**Smoothing**

The rate for a key with few historical flights would be entirely noise. Laplace-style smoothing pulls the estimate towards the global prior: `rate = (delayed + A × prior) / (n + A)` with `A = 20` pseudo-flights. Rare keys (a new airline that flew 10 times) stay near the overall historical rate rather than oscillating between 0 and 1.

**Stale history and `HIST_GAP_MONTHS`**

When the model is served in 2024 on data from a training run that ended in December 2023, every query flight sees history that is at least 1–12+ months old. The `HIST_GAP_MONTHS` feature tells the model how far back its newest visible history reaches (months between the flight's month and the newest fitted month). The model can therefore learn to discount stale history. Retraining on newly released live labels (continuous training) refreshes this, closing the gap.

---

### 2.5 Model Selection

**`HistGradientBoostingClassifier` (HGB)** from scikit-learn was chosen as the classifier for three reasons:

1. **Native NaN handling.** Airport window features that require real-time departure data are not available at inference time, so several history features may be `NaN` for flights with no prior history (e.g. a brand-new airline). HGB handles missing values internally at every split, with no imputation step needed.

2. **Computational efficiency.** The project specification explicitly requires computationally efficient approaches, as the VMs are limited to 4 GB RAM. HGB uses histogram binning, reducing a 1M-row float matrix to 255-bucket integer representations before tree growth. It trains in a fraction of the time of a naive gradient booster on the same data, while reaching comparable accuracy to LightGBM and XGBoost on tabular benchmarks.

3. **No extra dependencies.** HGB is part of scikit-learn, which the entire pipeline already depends on. Using LightGBM or CatBoost would introduce additional compiled dependencies that complicate the Docker build and self-hosted runner setup.

**Hyperparameters**

```python
max_iter    = 200        # number of boosting rounds
learning_rate = 0.1      # step size per round
class_weight  = "balanced"
random_state  = 42
```

`class_weight="balanced"` rescales the loss function so each class contributes equally regardless of its frequency. Without this, the gradient is dominated by the 79% `on_time` class and the model converges to predicting `on_time` almost exclusively. Because the evaluation metric is macro-F1, which treats all three classes equally, balanced weighting aligns the training objective with the evaluation objective.

`max_iter = 200` and `learning_rate = 0.1` are standard starting values for HGB. With the 1M-row training budget and histogram binning, 200 rounds complete in well under 10 minutes on VM1, satisfying the computational constraint.

---

### 2.6 Training Data Selection

VM1 has 4 GB of RAM. The 2022–2023 BTS dataset plus released live data exceeds 11 GB in pandas. Training on the full set is not feasible. The selection strategy in `select_training_rows` (`src/models/train.py`) uses two budgets controlled by `params.yaml`:

| Parameter | Default | Purpose |
|---|---|---|
| `max_train_rows` | 1 000 000 | Rows the classifier trains on |
| `history_rows` | 1 000 000 | Extra older rows for history / traffic features only |

**Recency-first ordering.** Live flights (recently released ground-truth rounds) are sorted newest-first and placed before 2022–2023 flights. This means that after a distribution shift (a new airline entering the market, a change in BTS reporting) the classifier adapts as quickly as possible to what the API is currently seeing.

**Classifier rows vs history rows.** The 1M newest flights become the training rows for the HGB classifier. An additional 1M rows sampled uniformly from the remaining older flights are used only to fit the `DelayHistoryFeatures` and `FlightFeatures` transformers. This ensures the delay history covers past months and the same calendar month of previous years, so the seasonal keys (`CARRIER_MONTH`, `ORIGIN_MONTH`, `DEST_MONTH`) are informed by multiple winters and summers even though the classifier itself is trained on recent data.

**Memory budget.** HGB internally copies the feature matrix into float64 for tree growth. At ~46 features per row, 1M rows occupy approximately 350 MB, well within VM1's memory ceiling.

---

### 2.7 Quality Gate

A newly trained model is only registered if it passes two checks evaluated on the hold-out test set:

| Check | Threshold | Rationale |
|---|---|---|
| `test_f1_macro` ≥ 0.33 | 0.33 | A model that always predicts `on_time` scores ~0.29 macro-F1; 0.33 rules this out |
| `pred_share_<class>` ≥ 0.01 | 1% | Prevents a model that technically scores 0.34 but never predicts `severe_delay` |

If either check fails, training exits with `QualityGateError` and no version is registered in MLflow. The API continues using the previously promoted model. This prevents a regression from reaching production silently.

The gate result is logged as a tag (`quality_gate = "passed"` / `"failed"`) in the MLflow run so it is visible in the experiment UI.

---

### 2.8 Refit After the Gate

After the quality gate passes, the pipeline is **refit on all available data** (including the test months) before being registered. The rationale is production-focused: the served model needs to be as up-to-date as possible, so the most recent patterns — including those in the test months — become part of its training set.

The gate itself is always evaluated on the **pre-refit** model's predictions (the model that never saw the test months). This avoids circularity: the test-set score remains an honest estimate of generalisation to future rounds. The pre-refit predictions are also saved as an MLflow artifact (`comparison/test_window.parquet`) for use by the champion–challenger comparison in continuous training.

---

### 2.9 Experiment Tracking with MLflow

Every training run logs the following to the MLflow server on VM1:

**Parameters logged**
- Classifier hyperparameters (`max_iter`, `learning_rate`, `class_weight`, `random_state`)
- History hyperparameters (`half_life_months`, `lag_months`, `smoothing`, etc.)
- Row budgets (`max_train_rows`, `history_rows`, `n_train`, `n_test`)
- Data provenance (`train_months`, `test_months`, `n_train_live`, `n_live_files`)
- `sample_frac` (1.0 in production runs; smaller values used for fast local checks)
- `refit_all_data` (whether the full refit was performed)

**Metrics logged**
- `test_f1_macro`, `test_accuracy`
- Per-class precision, recall, F1, and prediction share for each of the three labels

**Artifacts logged**
- Full `classification_report.txt` (precision, recall, F1 per class and weighted average)
- `confusion_matrix.csv`
- `comparison/test_window.parquet` (pre-refit predictions on the test window, used by `compare.py`)
- The fitted scikit-learn `Pipeline` registered as a versioned model under `flight_delay_model`

**Tags logged**
- `data_md5` — DVC MD5 hash of `flights_clean.parquet`, so every registered version points to the exact dataset it was trained on
- `live_data_md5` — hash of the live data files included in training
- `quality_gate` — `"passed"` or `"failed"`

The model is serialised with `cloudpickle` (MLflow's default `skops` serialiser refuses gradient-boosting models). The `code_paths=[src]` argument embeds the `src/` directory inside the MLflow model artifact so the model can be loaded on any machine — including the CI smoke-test runner — without requiring the repository to be present.

---

### 2.10 Model Registry and Promotion Flow

The MLflow Model Registry is used to track the lifecycle of every trained version. Three lifecycle states are used, implemented as MLflow **aliases**:

```
@staging     →  candidate under CI/CD test
@production  →  the version the API currently serves
(no alias)   →  registered but not yet tested, or superseded
```

The promotion sequence, triggered by the CI/CD pipeline, is:

1. **Train** (`src/models/train.py --stage`): a new version is trained, the quality gate is applied, and the version is registered and tagged `@staging`.
2. **Smoke test** (workflow 3): the staging model is loaded from MLflow, a live health check and an inference check are run against the endpoint.
3. **Promote** (`src/models/registry.py --from-alias staging`): the `@production` alias is moved to the version that passed the smoke test. The previous production version loses the alias but remains in the registry for rollback.

The API always loads `models:/flight_delay_model@production` at startup, so a rollback is as simple as moving the alias back to any prior version:

```bash
uv run python -m src.models.registry <previous_version>
```

Every promotion records `promoted_at` and `previous_production_version` as version-level tags in MLflow, so the promotion history is visible in the UI without reading git logs.

---

### 2.11 Champion–Challenger Comparison (Continuous Training)

When continuous training is triggered (by a drift or performance alert, see Section 4), a new model version is trained and must earn its `@production` alias by beating — or at least not meaningfully trailing — the current champion. This comparison is implemented in `src/models/compare.py`.

**Why a standard A/B evaluation would be unfair**

The registered challenger was refit on all months including the test window. It has seen every labelled flight available, so it cannot be scored on any of that data fairly. The champion, by contrast, was trained at an earlier point and has never seen the most recent months.

**The refit-aware comparison protocol**

1. The challenger is judged by the predictions its **pre-refit** model made on the test window (saved as `comparison/test_window.parquet` during training). This is an honest out-of-sample score for the challenger.
2. The champion is scored on the **same flights**, but restricted to those in months **after** the champion's newest training month. Both models are therefore scored on data that neither has trained on.
3. The challenger is scored by the predictions it already made (pre-refit); the champion is scored by running it in an **isolated Python subprocess** (`python -I`, no repository on `sys.path`) so its own bundled `src/` copy is used. This prevents the current codebase from breaking an older champion whose classes may have changed.

**The promotion rule (non-inferiority)**

The challenger wins if:
- At least 2 000 comparison flights are available (fewer flights → the macro-F1 variance is too high to trust the comparison).
- Challenger macro-F1 ≥ Champion macro-F1 − 0.01 (non-inferiority margin).
- For each airline and origin subgroup with ≥ 200 flights, the challenger's subgroup macro-F1 is not more than 0.02 below the champion's.

The margin is **negative** by design. The challenger's pre-refit model never saw the test months, while the champion was refit on its own test months. It is therefore structurally unlikely to be strictly better on those exact months. What retraining adds is the refit on the latest data, not a proven short-term improvement. The check guards against regression, not for a proven gain.

If the comparison passes, the challenger is promoted to `@production` and workflow 4 redeploys the API. The decision and all comparison scores are saved as version-level tags on the challenger in MLflow (`compare_result`, `compare_reason`, `compare_challenger_f1_macro`, `compare_champion_f1_macro`, `compare_worst_*_f1_macro`).

---

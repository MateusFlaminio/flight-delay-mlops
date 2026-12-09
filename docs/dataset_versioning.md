# Dataset Versioning

All datasets are versioned with DVC; Git only stores the small pointer files
(`data/raw/bts_22_23.csv.dvc`, `dvc.lock`, `data/joined.dvc`). The data itself lives
in the Cloudflare R2 remote `r2_remote` (`s3://dvc-laia`, see `.dvc/config`).

## Source

US Bureau of Transportation Statistics (BTS), Airline On-Time Performance Data:
<https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FGJ>

Only a subset of the BTS columns was downloaded. The project statement allows only
information available **before the scheduled departure** to be used for prediction;
the extra columns kept in the raw file are needed for cleaning and labelling only.

## Raw dataset — `data/raw/bts_22_23.csv`

| Version | Period | Notes |
| ------- | ------ | ----- |
| v1 | 2022-01 .. 2022-06 | Initial download used while building the pipeline |
| v2 (current) | 2022-01 .. 2023-12 | Full development period required by the project; 329.7 MB, md5 `1ba2ba7af677a075e32bae64d3577572` |

Fields:

| Field | Used as model input? | Purpose |
| ----- | -------------------- | ------- |
| `DAY_OF_WEEK` | yes | |
| `FL_DATE` | yes | Also used for chronological splits |
| `OP_UNIQUE_CARRIER` | yes | |
| `ORIGIN`, `ORIGIN_CITY_NAME` | yes | State derived from city name |
| `DEST`, `DEST_CITY_NAME` | yes | State derived from city name |
| `CRS_DEP_TIME`, `CRS_ARR_TIME` | yes | Scheduled local times (HHMM) |
| `DISTANCE` | yes | |
| `DEP_DELAY_GROUP` | **no** — post-departure (leakage) | Kept in the data only |
| `ARR_DELAY_GROUP` | **no** — label source | Converted into `ARR_DELAY_CLASS` |
| `CANCELLED`, `DIVERTED` | no | Filtering only |

## Processed dataset — `data/processed/flights_clean.parquet`

Produced by the `preprocess` stage (`src/data/preprocess.py`).

| Version | Changes |
| ------- | ------- |
| v1 | Removed cancelled, diverted and unlabelled flights; added `ARR_DELAY_CLASS` with 4 classes (0 = early, 1 = on time, 2 = moderate, 3 = severe) |
| v2 (current) | Early flights merged into on time (3 classes); `CANCELLED` and `DIVERTED` columns dropped; full 2022–2023 data |

Current version: 13,275,415 flights (2022-01-01 .. 2023-12-31, every month present),
md5 `b15ad084a62956fe363d7d63da4679f6`. Columns are the raw fields above minus
`CANCELLED`, `DIVERTED` and `ARR_DELAY_GROUP`, plus the label.

`ARR_DELAY_CLASS` is derived from `ARR_DELAY_GROUP` (15-minute groups):

| `ARR_DELAY_GROUP` | Class | Name |
| ----------------- | ----- | ---- |
| −2, −1, 0 | 1 | `on_time` (< 15 min) |
| 1, 2, 3 | 2 | `moderate_delay` (15 – 59 min) |
| 4 – 12 | 3 | `severe_delay` (≥ 60 min) |

## Feature dataset — `data/processed/features.parquet`

Produced by the `build_features` stage (`src/features/build_features.py`): all-numeric
features from `FlightFeatures`, plus `FL_DATE` and `ARR_DELAY_CLASS`. The fitted
transformer is saved as `data/processed/feature_builder.joblib`. This output is for
analysis (notebook 02); training reads `flights_clean.parquet` and fits
`FlightFeatures` inside its own pipeline.

## Live inference data — `data/joined/`

Predictions served in production joined with their delayed ground-truth labels,
appended and versioned automatically on VM1 (`data/joined.dvc`). See
[`dvc_live.md`](dvc_live.md).

## Traceability

- Every training run logs the md5 of the clean dataset as the MLflow tag `data_md5`
  (read from `dvc.lock`), together with the Git commit.
- To reproduce an older dataset version:

  ```bash
  git checkout <commit> -- dvc.lock data/raw/bts_22_23.csv.dvc
  uv run dvc checkout      # or: uv run dvc pull
  ```

- Any change to `src/data/preprocess.py` or the raw file reruns both stages on
  `uv run dvc repro`; commit the updated `dvc.lock` and `dvc push` the outputs.
  VM1 never reruns stages (no disk or RAM for it), and CI fails a PR whose
  `dvc.lock` doesn't match the stage code or params.

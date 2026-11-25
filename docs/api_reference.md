# API reference

## Request log

Every successful `POST /classify` appends one JSON line **per flight** to a daily file.
Failed requests (422, 500, 503) write nothing. If writing fails, the API still answers.

| | |
|---|---|
| Files | `requests-YYYY-MM-DD.jsonl` (UTC date the batch was served) |
| Directory | `REQUEST_LOG_DIR` (`/data/request_logs` in the container, `./request_logs` locally) |
| On VM2 | named docker volume `request_logs` (project `vm2_production`, so `vm2_production_request_logs`) |

### Fields

| Field | Description |
|---|---|
| `request_id` | uuid shared by every flight of the same batch (also returned in the `X-Request-ID` response header) |
| `row_index` | position of the flight in the batch (0-based); `request_id` + `row_index` is unique |
| `received_at` | UTC ISO-8601 time the batch was served |
| `model_uri` | e.g. `models:/flight_delay_model@production` |
| `model_version` | MLflow version behind that alias, or `null` if it couldn't be resolved |
| `DAY_OF_WEEK`, `FL_DATE`, `OP_UNIQUE_CARRIER`, `ORIGIN`, `ORIGIN_CITY_NAME`, `DEST`, `DEST_CITY_NAME`, `CRS_DEP_TIME`, `CRS_ARR_TIME`, `DISTANCE` | the input features, exactly as `FlightRecord` validated them |
| `prediction` | `on_time`, `moderate_delay` or `severe_delay` |

### Reading it

```python
import pandas as pd

logs = pd.concat(
    pd.read_json(p, lines=True) for p in sorted(log_dir.glob("requests-*.jsonl"))
)
```

To join with delayed labels, use the flight identity fields
(`FL_DATE`, `OP_UNIQUE_CARRIER`, `ORIGIN`, `DEST`, `CRS_DEP_TIME`).

### Getting the files off VM2

```bash
docker run --rm -v vm2_production_request_logs:/logs alpine ls /logs
docker cp flight-delay-api:/data/request_logs ./request_logs
```

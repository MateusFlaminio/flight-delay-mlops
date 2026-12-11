# Operations runbook

How the deployment looks in practice, what to check, and what is still done by hand.
Design and rationale are in [`architecture.md`](architecture.md); the VM2 → VM1 data
pipeline in [`dvc_live.md`](dvc_live.md); known gaps in [`improvements.md`](improvements.md).
State as checked on 8 Dec 2026.

## 1. Environment

Both VMs run Debian 12 with 2 vCPUs, 4 GB RAM and a 19 GB root disk. They're on the
university network; the login user is `admin` (credentials are shared within the team).

| | VM1 (`10.17.0.164`) | VM2 (`10.17.0.235`) |
| --- | --- | --- |
| **Role** | MLflow tracking + registry, training (workflows 2, 3, 5), live-data ingest (DVC) | Production API, monitoring and alerting (workflow 4) |
| **Containers** | `mlflow_server` (host port **5001** → 5000, `MLFLOW_PORT`), `mlflow_postgres`; `dvc-worker` (run by cron); training / serving containers during CI runs | `flight-delay-api` (**8080**), `flight-delay-monitoring-jobs`, `flight-delay-monitoring-exporter` (9101, internal only), `flight-delay-alert-webhook` (9102, internal), `alertmanager` (**9093**), `prometheus` (**9090**), `grafana` (**3000**) |
| **GitHub runner** | service `actions.runner.MateusFlaminio-flight-delay-mlops.VM1`, labels `[self-hosted, VM1]`, workspace `~/actions-runner/_work` | same, `VM2` |
| **Repository clone** | `~/flight-delay-mlops` on branch **`vm1-data`** (`vars.VM1_REPO_DIR`) | `~/flight-delay-mlops` on `main` |
| **Cron (user `admin`)** | 00:05 pull `ready/*.jsonl` from VM2 (`rsync --remove-source-files --include='*.jsonl' --exclude='*'`, `logs/transfer.log`); 00:10 ingest (`dvc-worker`, `logs/ingest.log`); 00:20 `git push origin vm1-data` (`logs/gitpush.log`) | every 5 min `~/rotate_inference.sh` (`~/rotate_inference.log`) |

**Which code runs where.** A deploy doesn't update the VM clones:
- Workflows 2–5 run from the runner's own checkout of the commit being built.
- **VM1's clone** (cron, `dvc-worker`) is at `1dc1e19` (30 Nov) plus the nightly
  `Add joined batches` commits. Its ingest code is unchanged on `main` since then.
  - To update it, merge `main` into `vm1-data` in that clone and rebuild `dvc-worker`
    (`docker compose --profile jobs build dvc-worker`).
  - Don't switch the clone to `main` (see `dvc_live.md`).
- **VM2's clone** is only used for manual `docker compose` runs and `vm2_setup.sh`.
  - Workflow 4 deploys from the runner's checkout, with the env from GitHub variables and
    secrets; VM2's `.env` is not read.
  - The clone has local edits (inference mount, `serving/data/` ignore rules) that `main`
    now contains. Drop them with
    `git checkout -- infrastructure/vm2_production/docker-compose.yml .gitignore .dockerignore`.

**Traffic.** The course leaderboard (`193.137.203.131`) sends batches of 1,000 flights to
`/classify`, in `mode="live"` and `mode="sandbox"`, and later posts the labels to `/labels`.
- It sends every few minutes, with gaps of up to about 15 min, plus a pause during a deploy.
- All live flights so far are from February 2024.

## 2. Repository rules

- **Branches:** feature branch → PR to `dev` → PR `dev` → `main`.
  - A repository ruleset on `main` requires **1 approving review**, and blocks deletion
    and force pushes.
  - The status checks aren't required by the ruleset, so wait for workflow 1 yourself.
- **`vm1-data`:** don't open PRs from it.
  - The nightly push keeps it on GitHub as the history of live-data versions.
  - Training reads the pointer straight from VM1's clone, so a copy of
    `data/joined.dvc` in `dev`/`main` is always behind and is ignored (overwritten by
    workflows 2 and 5).
  - PR #33 merged one such copy into `dev` and `main` on 8 Dec; that is harmless.
- **Where runs are listed:** runs started by `workflow_run` (workflow 2) show up under the
  repository's **default branch (`dev`)** in the Actions list, even when they build `main`.
  - The branch actually built is in the run's env (`SOURCE_BRANCH`, `SOURCE_SHA`).
- **Workflow 5** never starts on a push. It runs only by hand or from a retraining alert.
  - The alerts are `FeatureDriftDetected`, `ModelF1DropVsReference` and `SubgroupF1Gap`.
  - The webhook has a 6 h cooldown.

**Repository variables:** `REGISTRY`, `MLFLOW_TRACKING_URI` (`http://10.17.0.164:5001`),
`MLFLOW_EXPERIMENT_NAME`, `MLFLOW_MODEL_NAME`, `GF_SECURITY_ADMIN_USER`, `VM1_REPO_DIR`
(`/home/admin/flight-delay-mlops`), `INFERENCE_DATA_DIR`
(`/home/admin/flight-delay-mlops/serving/data/inference`).

**Secrets:** `DVC_ACCESS_KEY_ID`, `DVC_SECRET_ACCESS_KEY`, `GF_SECURITY_ADMIN_PASSWORD`,
`RETRAIN_DISPATCH_TOKEN`.

## 3. Checks

### After a deploy (workflow 4)

| Check | How (on VM2) | Expected |
| ----- | ------------ | -------- |
| Model | `curl -s localhost:8080/health` | `model_loaded: true`, `model_version` = the new `@production` |
| Containers | `docker ps` | 7 containers up; API, exporter and webhook `healthy` |
| Memory / disk | `free -m`, `df -h /` | ≥ 1.5 GB available; disk < 90 % |
| Batch logs | `ls -la ~/flight-delay-mlops/serving/data/inference`; `tail ~/rotate_inference.log` | `active.jsonl` grows once traffic resumes; a `rotated …` line every 5 min with traffic |
| Drift job | `docker logs --tail 5 flight-delay-monitoring-jobs` | no `FileNotFoundError` (see §4 for the reference sample) |
| Daily evaluation round | `docker exec flight-delay-monitoring-jobs ls /data/monitoring/rounds /data/monitoring/rounds_done` | yesterday's `round_<day>.json` once live labels came in; its marker in `rounds_done/`. `docker logs` shows `Round <day>, model version N` or `evaluation of <day> failed` (retried every 15 min for 7 days; later days wait behind it) |
| Prometheus | `curl -s localhost:9090/api/v1/targets` | 4 targets `up` |
| Retraining trigger | `docker logs flight-delay-alert-webhook \| head` | `Retraining trigger on for [...]` |
| Grafana | `http://10.17.0.235:3000` | login works; dashboards 1 and 2 have data; dashboard 3 needs a round (§4) |

### Every morning (live data)

| Check | Where | Expected |
| ----- | ----- | -------- |
| Pull | VM1 `logs/transfer.log` | only `*.jsonl` files, no `.tmp` |
| Ingest | VM1 `logs/ingest.log` | `joined_live=N … mismatched=0`, then a commit `Add joined batches <date>` |
| Push | VM1 `logs/gitpush.log` | `vm1-data` pushed |
| Stranded files | VM1 `staging/`, VM2 `serving/data/inference/rotating/` | empty after the nightly run |

## 4. Manual steps

| Step | When | How |
| ---- | ---- | --- |
| Drift reference sample | once per new `monitoring_data` volume (the first full deploy on 8 Dec created it empty) | `architecture.md` §8, "One-time setup" |
| Evaluation round backfill | only for labels posted before the daily rounds were deployed, or a lost day (daily rounds are automatic, §3) | `architecture.md` §8, "Backfill". Run it in a memory-capped container, and expect performance alerts (and possibly a retraining run) right after |
| VM2 inference folder | once per VM2 | `bash infrastructure/vm2_production/scripts/vm2_setup.sh`; workflow 4 refuses to deploy without `$INFERENCE_DATA_DIR/ready` |
| Grafana admin login | once | repository variable `GF_SECURITY_ADMIN_USER` and secret `GF_SECURITY_ADMIN_PASSWORD`; the compose file refuses to start without them |

## 5. Disk

Both root disks are 19 GB and fill up quickly. A full VM1 disk breaks the ingest, training
and MLflow's Postgres.

**VM1:**
- **Runner workspace, about 4 GB.** Each training run leaves the DVC data it pulled in the
  checkout until the next run cleans it.
- **Docker build cache and images.** CI pulls `training:<sha>` and `serving:<sha>` for every
  commit it builds. Layers are shared, but tags and build cache pile up.
- On 8 Dec the disk reached 100 % (145 MB free) after a day of runs. `docker builder prune -af`
  freed 2.4 GB (90 %, 1.9 GB free).
- Removing old `:<sha>` tags frees nothing while a newer image shares their layers.

**VM2:**
- **The API's request logs** (`request_logs` volume) grow by about 150 MB a day:
  - `monitoring-jobs` gzips days older than 8 days (`REQUEST_LOG_COMPRESS_AFTER_DAYS`), which
    makes them roughly ten times smaller. The first pass after the deploy compresses the backlog
    since 28 Nov;
  - set `REQUEST_LOG_DELETE_AFTER_DAYS` to delete old days too (default 0, keep);
  - check with `docker exec flight-delay-monitoring-jobs ls -la /data/request_logs`.
- **Old serving images** accumulate.
- **Leftover pre-rotation logs:** `~/flight-delay-mlops/data/inference/active*.jsonl`
  (946 MB, root-owned), from before the inference folder moved.
  - Their live lines were extracted to `ready/*_backfill.jsonl` on 8 Dec.
  - Delete them with `sudo` once the 9 Dec ingest has joined them.

**Safe to remove when no job is running** (`pgrep -x Runner.Worker` prints nothing):
- `docker builder prune -af`;
- `docker image prune -f`;
- `docker rmi` of images no container uses.

Keep the images of the current `main` commit and `:staging` / `:production`.

## 6. Incident log

| Date | What happened | Resolution |
| ---- | ------------- | ---------- |
| 28 Nov–4 Dec | **The API wrote its batch logs to the old folder `data/inference`, which no cron rotated.** 224 live requests (about 224k labelled flights) never reached VM1 | Compose mount aligned on `serving/data/inference`, with `INFERENCE_DATA_DIR` absolute in workflow 4. The live lines were recovered into `ready/` on 8 Dec |
| 6–8 Dec | **One batch was lost every night.** The 00:05 pull copied and deleted the 00:05 rotation's `.tmp` files | New rotation (via `rotating/`) on VM2, and a `*.jsonl` filter on the VM1 pull (8 Dec). The 8 Dec batch was recovered from VM1 `staging/` |
| 8 Dec | **The drift job failed after the first full deploy:** no reference sample in the new volume | Sample built from `flights_clean.parquet` and copied in |
| 8 Dec | **Round 1 fired `SubgroupF1Gap`,** which started workflow 5 on `main` ([run 48104330920](https://github.com/MateusFlaminio/flight-delay-mlops/actions/runs/48104330920)). It kept the champion (no flights after 2024-02) | Fixed 10 Dec: round alerts now judge only the serving version, need ≥ 2000 flights per model and ≥ 200 per subgroup (`improvements.md`) |
| 8 Dec | **VM1's disk was at 100 %** | Build cache pruned (§5) |

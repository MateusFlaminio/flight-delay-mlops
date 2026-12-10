#!/bin/sh
# Pull the data training reads with DVC, then train. Arguments go to src.models.train.
#
# Expects the repo checkout mounted at /workspace, plus these env vars:
#   AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY  (DVC remote credentials)
#   MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME, MLFLOW_MODEL_NAME
#
# Pulls only what train.py reads, and never runs `dvc repro`: VM1 has ~3 GB of free
# disk and a 3 GB container, while the full DVC data is ~2 GB (x2 with the cache)
# and build_features needs ~9 GB of RAM. Stages are rebuilt on a dev machine
# (`dvc repro && dvc push`, then commit dvc.lock); CI fails a PR whose dvc.lock
# doesn't match the code (.github/scripts/check_dvc_lock.py).
set -eu

# The mounted checkout is owned by another uid; without this git refuses to work
git config --global --add safe.directory /workspace

# Link files from the DVC cache instead of copying them, so each file is on disk once.
# --local writes .dvc/config.local, which is git-ignored and cleaned with the checkout.
dvc config --local cache.type hardlink,copy

# 2022-23 flights, as preprocessed on a dev machine (~150 MB)
dvc pull data/processed/flights_clean.parquet

# Live data: workflows 2 and 5 copy VM1's committed data/joined.dvc into the checkout
# (infrastructure/vm1_tracking/scripts/fetch_joined_pointer.sh). Pull it strictly, so a
# pointer whose data isn't on R2 fails the run instead of silently training without it.
if [ -f data/joined.dvc ]; then
  dvc pull data/joined
fi

exec python -m src.models.train "$@"

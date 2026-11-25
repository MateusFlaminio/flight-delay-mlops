#!/bin/sh
# Pull and rebuild the data with DVC, then train. Arguments go to src.models.train.
#
# Expects the repo checkout mounted at /workspace, plus these env vars:
#   AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY  (DVC remote credentials)
#   MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME, MLFLOW_MODEL_NAME
set -eu

# The mounted checkout is owned by another uid; without this git refuses to work
git config --global --add safe.directory /workspace

# --allow-missing: outputs not yet in the remote are left for repro to build
dvc pull --run-cache --allow-missing
dvc repro
dvc status

exec python -m src.models.train "$@"

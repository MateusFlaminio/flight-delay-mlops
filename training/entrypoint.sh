#!/bin/sh
# Pull and rebuild the data with DVC, then train. Arguments go to src.models.train.
#
# Expects the repo checkout mounted at /workspace, plus these env vars:
#   AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY  (DVC remote credentials)
#   MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME, MLFLOW_MODEL_NAME
set -eu

# The mounted checkout is owned by another uid; without this git refuses to work
git config --global --add safe.directory /workspace

# Live data: workflows 2 and 5 copy VM1's committed data/joined.dvc into the checkout
# (infrastructure/vm1_tracking/scripts/fetch_joined_pointer.sh). Pull it strictly, so a
# pointer whose data isn't on R2 fails the run instead of silently training without it.
if [ -f data/joined.dvc ]; then
  dvc pull data/joined
fi

# --allow-missing: outputs not yet in the remote are left for repro to build
dvc pull --run-cache --allow-missing
dvc repro
dvc status

exec python -m src.models.train "$@"

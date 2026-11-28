#!/bin/sh
# Runs inside the dvc-worker container.
# Joins predictions with labels, then versions/pushes only the fully joined data.
set -eu

cd /flight-delay-mlops
git config --global --add safe.directory /flight-delay-mlops
mkdir -p staging data/joined data/sandbox data/pending

# 1. Join (unmatched rows stay in data/pending, nothing is sent for them)
python infrastructure/vm1_tracking/scripts/join_and_stage.py

# 2. Nothing joined yet at all -> nothing to version
[ -n "$(ls -A data/joined 2>/dev/null)" ] || { echo "No joined data yet."; exit 0; }

# 3. Version + upload. Re-running is harmless: DVC only uploads what is new,
#    and this also retries any earlier push that failed.
dvc add data/joined
dvc push

# 4. Record the pointer file in Git (local commit only, no push). Delete if you don't want Git.
git add data/joined.dvc data/.gitignore
git diff --cached --quiet || git \
  -c user.name="vm1-ingest" -c user.email="vm1-ingest@localhost" \
  commit -m "Add joined batches $(date -u +%Y%m%d_%H%M)"
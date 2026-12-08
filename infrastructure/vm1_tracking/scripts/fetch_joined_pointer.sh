#!/usr/bin/env bash
# Re-run under bash if started with `sh fetch_joined_pointer.sh` (this script uses bash features)
[ -n "${BASH_VERSION:-}" ] || exec bash "$0" "$@"
# Runs on the VM1 runner host, before training (workflows 2 and 5).
#
# The ingest cron (ingest.sh) versions the live data in VM1's own clone: `dvc add
# data/joined`, `dvc push` to R2, then a *local* commit of data/joined.dvc. The runner's
# checkout never has that pointer, so this copies it in; the training container then
# pulls exactly that version from R2 (training/entrypoint.sh) and train.py adds it.
#
# It copies the COMMITTED pointer (HEAD), not the working-tree file: ingest.sh commits
# only after `dvc push` succeeded, while `dvc add` rewrites the working-tree file before
# the push, so after a failed push that file could point to data that isn't on R2.
#
# Usage: bash fetch_joined_pointer.sh [<vm1_repo_dir>] [<checkout_dir>]
#   defaults: $VM1_REPO_DIR (repository variable) and the current directory.
# Nothing to fetch (variable unset, not a git repo, no pointer committed yet) is a
# warning, not an error: training then runs on the 2022-23 data only.
set -euo pipefail

SRC="${1:-${VM1_REPO_DIR:-}}"
DEST="${2:-.}"
POINTER="data/joined.dvc"

skip() {
  echo "::warning::No live data for training: $1. Training uses the 2022-23 data only."
  exit 0
}

[ -n "$SRC" ] || skip "VM1_REPO_DIR is not set"
# safe.directory: VM1's clone belongs to another user than the runner
GIT=(git -c "safe.directory=$SRC" -C "$SRC")
# Must be the clone's root, not a folder inside some other repository
top="$("${GIT[@]}" rev-parse --show-toplevel 2>/dev/null)" || skip "$SRC is not a git repository"
[ "$top" = "$(cd "$SRC" && pwd -P)" ] || skip "$SRC is not the root of a git clone (root: $top)"
content="$("${GIT[@]}" show "HEAD:$POINTER" 2>/dev/null)" \
  || skip "$SRC has no committed $POINTER yet"

mkdir -p "$DEST/data"
printf '%s\n' "$content" > "$DEST/$POINTER"
commit="$("${GIT[@]}" log -1 --format='%h %cd' --date=iso -- "$POINTER")"
echo "Live data pointer from $SRC (commit $commit):"
grep -E '^\s*-?\s*(md5|nfiles|size):' "$DEST/$POINTER" || true

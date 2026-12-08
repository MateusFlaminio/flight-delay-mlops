#!/usr/bin/env bash
# Re-run under bash if started with `sh vm2_setup.sh`
[ -n "${BASH_VERSION:-}" ] || exec bash "$0" "$@"
# One-time VM2 host setup: data folders, rotation script, hourly rotation cron.
# Data lives inside the repo at <repo>/serving/data/inference (override with DATA_DIR=...).
# Usage: bash vm2_setup.sh [container_gid]
#   container_gid is only needed if the inference container runs as a non-root user
#   whose group differs from yours (that case needs sudo for chgrp).
# Safe to re-run (idempotent).
set -euo pipefail

if ! REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && git rev-parse --show-toplevel 2>/dev/null)"; then
  [ -n "${DATA_DIR:-}" ] || { echo "Run this script from inside the repo, or set DATA_DIR=/absolute/path"; exit 1; }
  REPO_ROOT=""
fi
DATA_DIR="${DATA_DIR:-$REPO_ROOT/serving/data/inference}"
CONTAINER_GID="${1:-}"
ROTATE_SCRIPT="$HOME/rotate_inference.sh"
ROTATE_LOG="$HOME/rotate_inference.log"

# --- 1. Data folders (inside the repo, owned by you: no sudo needed) -------
echo "==> Creating $DATA_DIR"
mkdir -p "$DATA_DIR/ready" "$DATA_DIR/rotating"
chmod 2775 "$DATA_DIR"
chmod 755 "$DATA_DIR/ready"     # only the host user writes here (rsync deletes from it)
chmod 755 "$DATA_DIR/rotating"  # half-rotated files, never pulled by VM1
if [ -n "$CONTAINER_GID" ] && [ "$CONTAINER_GID" != "$(id -g)" ]; then
  sudo chgrp "$CONTAINER_GID" "$DATA_DIR"
fi

# --- 2. Keep logs out of Git and out of the Docker build context -----------
if [ -n "$REPO_ROOT" ]; then
  for f in .gitignore .dockerignore; do
    touch "$REPO_ROOT/$f"
    grep -qxF "serving/data/" "$REPO_ROOT/$f" || echo "serving/data/" >> "$REPO_ROOT/$f"
  done
fi

# --- 3. Rotation script -----------------------------------------------------
# Moves active.jsonl and active_labels.jsonl into rotating/, waits for in-flight writes
# to finish, then moves them into ready/ as .jsonl. A file only appears in ready/ when it
# is complete, so VM1's rsync (which deletes what it copies) can never take, and delete,
# a half-rotated batch, whatever its filters and whenever it runs. (Before, the .tmp
# files sat in ready/ for 5 s: an rsync at that moment removed them, and ingest never
# read them.)
echo "==> Writing $ROTATE_SCRIPT"
cat > "$ROTATE_SCRIPT" <<'ROT'
#!/usr/bin/env bash
set -euo pipefail
D="__DATA_DIR__"
mkdir -p "$D/rotating" "$D/ready"
ts=$(date +%Y%m%d_%H%M)
moved=0
# predictions -> batch_<ts>.jsonl, ground-truth answers -> labels_<ts>.jsonl
for pair in "active.jsonl:batch" "active_labels.jsonl:labels"; do
  src="$D/${pair%%:*}"; prefix="${pair##*:}"
  if [ -s "$src" ]; then
    mv "$src" "$D/rotating/${prefix}_$ts.jsonl"
    moved=1
  fi
done
[ "$moved" -eq 1 ] || exit 0                 # nothing to rotate
sleep 5                                      # let in-flight writes finish
# Same filesystem: each mv is atomic, so ready/ only ever holds complete files
for f in "$D"/rotating/*.jsonl; do
  if [ -e "$f" ]; then mv "$f" "$D/ready/"; fi
done
echo "$(date -u +%FT%TZ) rotated $ts"
ROT
sed -i "s|__DATA_DIR__|$DATA_DIR|" "$ROTATE_SCRIPT"
chmod +x "$ROTATE_SCRIPT"

# --- 4. Cron (hourly, no duplicates) ----------------------------------------
echo "==> Installing cron job"
ROTATE_CMD="0 * * * * flock -n /tmp/vm2_rotate.lock $ROTATE_SCRIPT >> $ROTATE_LOG 2>&1"
CURRENT="$(crontab -l 2>/dev/null || true)"
case "$CURRENT" in
  *"vm2_rotate.lock"*) ;;
  *) printf '%s\n%s\n' "$CURRENT" "$ROTATE_CMD" | sed '/./,$!d' | crontab - ;;
esac
crontab -l

echo
echo "Data folder:   $DATA_DIR"
echo "Ready folder:  $DATA_DIR/ready   <- pass this path to dvc_setup.sh on VM1"
echo
echo "Remaining manual steps on VM2:"
echo "  1. Add the volume to the inference service (infrastructure/vm2_production/docker-compose.yml) and restart it:"
echo "       - ../../serving/data/inference:/app/data/inference"
echo "  2. Allow SSH from VM1 only:  sudo ufw allow from <vm1_ip> to any port 22"
echo "  3. Run dvc_setup.sh on VM1 (it copies VM1's SSH key here)."

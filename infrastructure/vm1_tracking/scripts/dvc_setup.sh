#!/usr/bin/env bash
# Re-run under bash if started with `sh dvc_setup.sh` (this script uses bash features)
[ -n "${BASH_VERSION:-}" ] || exec bash "$0" "$@"
# One-time VM1 setup: links VM1 -> VM2 over SSH and installs/updates the cron jobs.
# Usage: bash dvc_setup.sh <vm2_user> <vm2_ip> <vm2_ready_dir>
# Example: bash dvc_setup.sh admin 10.0.0.2 /home/admin/flight-delay-mlops/serving/data/inference/ready
# Safe to re-run (idempotent; updates existing pull/ingest cron entries in place).
set -euo pipefail

USAGE="Usage: $0 <vm2_user> <vm2_ip> <vm2_ready_dir>"
VM2_USER="${1:?$USAGE}"
VM2_IP="${2:?$USAGE}"
VM2_READY_DIR="${3:?$USAGE}"
VM2_READY_DIR="${VM2_READY_DIR%/}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && git rev-parse --show-toplevel)"
COMPOSE_DIR="$REPO_ROOT/infrastructure/vm1_tracking"
INGEST_SCRIPT_REL="infrastructure/vm1_tracking/scripts/ingest.sh"

[ -f "$REPO_ROOT/$INGEST_SCRIPT_REL" ] \
  || { echo "Missing $REPO_ROOT/$INGEST_SCRIPT_REL"; exit 1; }

# --- 1. Local directories & gitignore ----------------------------------------
echo "==> Ensuring local staging, logs, and data directories exist"
mkdir -p "$REPO_ROOT/staging" "$REPO_ROOT/logs" "$REPO_ROOT/data/sandbox"
touch "$REPO_ROOT/.gitignore"
for entry in "staging/" "logs/" "data/pending/" "data/sandbox/"; do
  grep -qxF "$entry" "$REPO_ROOT/.gitignore" || echo "$entry" >> "$REPO_ROOT/.gitignore"
done

# --- 2. SSH link to VM2 (VM1 -> VM2 only) ------------------------------------
echo "==> Setting up passwordless SSH to $VM2_USER@$VM2_IP"
[ -f "$HOME/.ssh/id_ed25519" ] || ssh-keygen -t ed25519 -N "" -f "$HOME/.ssh/id_ed25519"
if ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$VM2_USER@$VM2_IP" true 2>/dev/null; then
  ssh-copy-id "$VM2_USER@$VM2_IP"   # asks for the VM2 password once
fi
ssh -o BatchMode=yes -o ConnectTimeout=10 "$VM2_USER@$VM2_IP" "ls -d -- '$VM2_READY_DIR'" >/dev/null \
  || { echo "Cannot list $VM2_READY_DIR on VM2 (check the folder exists and permissions)"; exit 1; }
echo "    SSH OK"

# --- 3. Cron jobs (replace previous entries cleanly, no duplicates) ----------
echo "==> Installing cron jobs"
SSH_OPTS="ssh -o BatchMode=yes -o ConnectTimeout=10"
# --include/--exclude: only complete *.jsonl files. rsync deletes what it copies from VM2,
# so it must never take a file that is still being rotated (VM2 keeps those in
# rotating/, and an older rotation script left *.jsonl.tmp files in ready/).
PULL_CMD="*/30 * * * * flock -n /tmp/vm1_pull.lock rsync -az --remove-source-files -e \"$SSH_OPTS\" --include='*.jsonl' --exclude='*' $VM2_USER@$VM2_IP:'$VM2_READY_DIR/' '$REPO_ROOT/staging/' >> '$REPO_ROOT/logs/pull.log' 2>&1"
INGEST_CMD="5,35 * * * * cd '$COMPOSE_DIR' && flock -n /tmp/vm1_ingest.lock docker compose --profile jobs run --rm -T dvc-worker sh '$INGEST_SCRIPT_REL' >> '$REPO_ROOT/logs/ingest.log' 2>&1"

CURRENT="$(crontab -l 2>/dev/null || true)"
FILTERED="$(printf '%s\n' "$CURRENT" | grep -vE 'vm1_pull\.lock|vm1_ingest\.lock' || true)"
printf '%s\n%s\n%s\n' "$FILTERED" "$PULL_CMD" "$INGEST_CMD" | sed '/./,$!d' | crontab -
crontab -l

echo "Done."

#!/usr/bin/env bash
# Re-run under bash if started with `sh dvc_setup.sh` (this script uses bash features)
[ -n "${BASH_VERSION:-}" ] || exec bash "$0" "$@"
# One-time VM1 setup: links VM1 -> VM2 over SSH and installs the cron jobs.
# Assumes staging/, logs/, scripts/ingest.sh and the Docker setup already exist.
# Usage: bash dvc_setup.sh admin <vm2_ip> /home/admin/flight-delay-mlops/serving/data/inference/ready
# Safe to re-run (idempotent).
set -euo pipefail

VM2_USER="${1:?Usage: $0 <vm2_user> <vm2_ip>}"
VM2_IP="${2:?Usage: $0 <vm2_user> <vm2_ip>}"
VM2_READY_DIR="/var/data/inference/ready"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && git rev-parse --show-toplevel)"
COMPOSE_DIR="$REPO_ROOT/infrastructure/vm1_tracking"

# --- 1. SSH link to VM2 (VM1 -> VM2 only) -----------------------------------
echo "==> Setting up passwordless SSH to $VM2_USER@$VM2_IP"
[ -f "$HOME/.ssh/id_ed25519" ] || ssh-keygen -t ed25519 -N "" -f "$HOME/.ssh/id_ed25519"
if ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$VM2_USER@$VM2_IP" true 2>/dev/null; then
  ssh-copy-id "$VM2_USER@$VM2_IP"   # asks for the VM2 password once
fi
ssh -o BatchMode=yes "$VM2_USER@$VM2_IP" "ls $VM2_READY_DIR" >/dev/null \
  || { echo "Cannot list $VM2_READY_DIR on VM2 (check the folder exists and permissions)"; exit 1; }
echo "    SSH OK"

# --- 2. Cron jobs (merged with existing crontab, no duplicates) -------------
echo "==> Installing cron jobs"
PULL_CMD="*/30 * * * * flock -n /tmp/vm1_pull.lock rsync -az --remove-source-files --include='*.jsonl' --exclude='*' $VM2_USER@$VM2_IP:$VM2_READY_DIR/ $REPO_ROOT/staging/ >> $REPO_ROOT/logs/pull.log 2>&1"
INGEST_CMD="5,35 * * * * cd $COMPOSE_DIR && flock -n /tmp/vm1_ingest.lock docker compose --profile jobs run --rm -T dvc-worker sh /app/scripts/ingest.sh >> $REPO_ROOT/logs/ingest.log 2>&1"

CURRENT="$(crontab -l 2>/dev/null || true)"
NEW="$CURRENT"
case "$CURRENT" in *"vm1_pull.lock"*) ;;   *) NEW="$NEW"$'\n'"$PULL_CMD" ;; esac
case "$CURRENT" in *"vm1_ingest.lock"*) ;; *) NEW="$NEW"$'\n'"$INGEST_CMD" ;; esac
printf '%s\n' "$NEW" | sed '/./,$!d' | crontab -
crontab -l

echo "Done."
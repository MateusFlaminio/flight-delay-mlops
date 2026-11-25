#!/usr/bin/env bash
# Re-run under bash if started with `sh vm2_setup.sh`
[ -n "${BASH_VERSION:-}" ] || exec bash "$0" "$@"
# One-time VM2 host setup: data folders, rotation script, hourly rotation cron.
# Usage: bash vm2_setup.sh [container_gid]
#   container_gid = group ID the inference container runs as (default: your own GID).
# Safe to re-run (idempotent).
set -euo pipefail

DATA_DIR="/var/data/inference"
CONTAINER_GID="${1:-$(id -g)}"
ROTATE_SCRIPT="$HOME/rotate_inference.sh"
ROTATE_LOG="$HOME/rotate_inference.log"

# --- 1. Data folders --------------------------------------------------------
# Owner = you (cron, rsync and mv run as you). Group = container's GID, so the
# container can create and append active.jsonl. setgid keeps the group on new files.
echo "==> Creating $DATA_DIR"
sudo mkdir -p "$DATA_DIR/ready"
sudo chown -R "$(id -u):$CONTAINER_GID" "$DATA_DIR"
sudo chmod 2775 "$DATA_DIR"
chmod 755 "$DATA_DIR/ready"     # only the host user writes here (rsync deletes from it)

# --- 2. Rotation script -----------------------------------------------------
# Moves active.jsonl and active_labels.jsonl into ready/ as .tmp, waits for in-flight writes to finish,
# then renames to .jsonl. VM1 only pulls *.jsonl, so it never takes a partial batch.
echo "==> Writing $ROTATE_SCRIPT"
cat > "$ROTATE_SCRIPT" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
D="__DATA_DIR__"
ts=$(date +%Y%m%d_%H%M)
moved=0
# predictions -> batch_<ts>.jsonl, ground-truth answers -> labels_<ts>.jsonl
for pair in "active.jsonl:batch" "active_labels.jsonl:labels"; do
  src="$D/${pair%%:*}"; prefix="${pair##*:}"
  if [ -s "$src" ]; then
    mv "$src" "$D/ready/${prefix}_$ts.jsonl.tmp"
    moved=1
  fi
done
[ "$moved" -eq 1 ] || exit 0                 # nothing to rotate
sleep 5                                      # let in-flight writes finish
for f in "$D"/ready/*.jsonl.tmp; do
  if [ -e "$f" ]; then mv "$f" "${f%.tmp}"; fi
done
echo "$(date -u +%FT%TZ) rotated $ts"
EOF
sed -i "s|__DATA_DIR__|$DATA_DIR|" "$ROTATE_SCRIPT"
chmod +x "$ROTATE_SCRIPT"

# --- 3. Cron (hourly, no duplicates) ----------------------------------------
echo "==> Installing cron job"
ROTATE_CMD="0 * * * * flock -n /tmp/vm2_rotate.lock $ROTATE_SCRIPT >> $ROTATE_LOG 2>&1"
CURRENT="$(crontab -l 2>/dev/null || true)"
case "$CURRENT" in
  *"vm2_rotate.lock"*) ;;
  *) printf '%s\n%s\n' "$CURRENT" "$ROTATE_CMD" | sed '/./,$!d' | crontab - ;;
esac
crontab -l

echo
echo "Done. Remaining manual steps on VM2:"
echo "  1. Add the volume mount to the inference service and restart it:"
echo "       - $DATA_DIR:/app/data/inference"
echo "  2. Allow SSH from VM1 only:  sudo ufw allow from <vm1_ip> to any port 22"
echo "  3. Run dvc_setup.sh on VM1 (it copies VM1's SSH key here)."
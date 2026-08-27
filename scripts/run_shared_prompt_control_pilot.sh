#!/usr/bin/env sh
set -u

: "${PCL_PILOT_ROOT:?PCL_PILOT_ROOT must name the established Pilot root}"

repo="$PCL_PILOT_ROOT/work/repo"
python="$PCL_PILOT_ROOT/envs/granite/bin/python"
spec="$repo/examples/prompt_control_iclr26.yaml"
out="$PCL_PILOT_ROOT/work/pilot_reports/shared_gpu_20260827"
log="$PCL_PILOT_ROOT/logs/shared_supervisor_20260827.log"
attempt="$PCL_PILOT_ROOT/logs/.shared_supervisor_attempt.tmp"

cd "$repo" || exit 2

while :; do
  env \
    PYTHONNOUSERSITE=1 \
    PYTHONPATH="$repo/src" \
    HF_HUB_DISABLE_XET=1 \
    HF_HUB_ENABLE_HF_TRANSFER=0 \
    PCL_PILOT_LOCK_DIR="$PCL_PILOT_ROOT/work/locks" \
    "$python" -m promptcontrollab diagnose prompt-control \
      --spec "$spec" \
      --out "$out" >"$attempt" 2>&1
  status=$?
  date -Is >>"$log"
  sed -n '1,120p' "$attempt" >>"$log"
  if [ "$status" -ne 0 ]; then
    exit "$status"
  fi
  if ! grep -Eq '^Prompt-control diagnosis status: (QUEUED|RUNNING|PREEMPTED)$' "$attempt"; then
    exit 0
  fi
  sleep 60
done

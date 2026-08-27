#!/usr/bin/env bash
set -uo pipefail

: "${PCL_PILOT_ROOT:?PCL_PILOT_ROOT must name the established Pilot root}"

repo_root="${PCL_PILOT_ROOT}/work/repo"
spec_path="${repo_root}/examples/prompt_control_iclr26.yaml"
out_dir="${PCL_PILOT_ROOT}/work/pilot_reports"
canonical_root="${PCL_PILOT_ROOT}/evidence/prompt-control-iclr26-three-model-pilot"
worker_root="${canonical_root}.workers"
profile_root="${PCL_PILOT_ROOT}/runtime_profiles"
log_root="${PCL_PILOT_ROOT}/logs"
lock_root="/tmp/pcl-pilot-locks"
gpu_index=1

mkdir -p "${worker_root}" "${profile_root}" "${log_root}" "${lock_root}"

gpu_ready() {
  python3 - "${gpu_index}" <<'PY'
import subprocess
import sys

query = subprocess.run(
    [
        "nvidia-smi",
        f"--id={int(sys.argv[1])}",
        "--query-gpu=memory.free,utilization.gpu,utilization.memory",
        "--format=csv,noheader,nounits",
    ],
    check=False,
    capture_output=True,
    text=True,
)
if query.returncode != 0:
    raise SystemExit(1)
fields = [field.strip() for field in query.stdout.strip().split(",")]
if len(fields) != 3:
    raise SystemExit(1)
free_memory, gpu_util, memory_util = map(int, fields)
raise SystemExit(0 if free_memory >= 57344 and max(gpu_util, memory_util) <= 70 else 1)
PY
}

run_model() {
  local model_id="$1"
  local environment_name="$2"
  local model_slug="$3"
  local python_executable="${PCL_PILOT_ROOT}/envs/${environment_name}/bin/python"
  local log_path="${log_root}/gpu1_remaining_${model_slug}_20260827.log"
  local shard_dir="${worker_root}/${model_slug}"

  exec >>"${log_path}" 2>&1
  echo "lane_started gpu=${gpu_index} model=${model_id}"
  while ! gpu_ready; do
    echo "waiting_for_gpu1_capacity"
    sleep 60
  done

  (
    flock -x 9
    echo "profile_started"
    CUDA_VISIBLE_DEVICES="${gpu_index}" \
    HF_HUB_DISABLE_XET=1 \
    HF_HUB_ENABLE_HF_TRANSFER=0 \
    PYTHONNOUSERSITE=1 \
      "${python_executable}" -m promptcontrollab.prompt_control_shared_supervisor \
      _profile-model \
      --spec "${spec_path}" \
      --model "${model_id}" \
      --gpu-index "${gpu_index}" \
      --runtime-profile-root "${profile_root}" || {
        echo "model_finished reason=profile_process_failed"
        exit 0
      }

    "${python_executable}" - "${profile_root}/${model_slug}/profile.json" <<'PY'
import json
import pathlib
import sys

profile = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
raise SystemExit(0 if profile.get("eligible") is True else 2)
PY
    if [[ $? -ne 0 ]]; then
      echo "model_finished reason=profile_ineligible"
      exit 0
    fi

    echo "worker_started"
    CUDA_VISIBLE_DEVICES="${gpu_index}" \
    HF_HUB_DISABLE_XET=1 \
    HF_HUB_ENABLE_HF_TRANSFER=0 \
    PYTHONNOUSERSITE=1 \
    PCL_PILOT_MODEL_ID="${model_id}" \
    PCL_PILOT_EVIDENCE_DIR="${shard_dir}" \
    PCL_PILOT_BUDGET_PATH="${canonical_root}/runtime_budget.json" \
    PCL_PILOT_EXECUTION_ATTEMPT=1 \
    PCL_PILOT_DEFER_OUTPUTS=1 \
    PCL_PILOT_GPU_INDEX="${gpu_index}" \
      "${python_executable}" -m promptcontrollab diagnose prompt-control \
      --spec "${spec_path}" \
      --out "${out_dir}"
    worker_status=$?
    echo "worker_exited status=${worker_status}"
    exit 0
  ) 9>"${lock_root}/gpu-${gpu_index}.lock"
}

run_model \
  "mistralai/Ministral-3-8B-Instruct-2512-BF16" \
  "ministral" \
  "ministral"
run_model \
  "Qwen/Qwen3.5-9B" \
  "qwen35" \
  "qwen35"

exec env PCL_PILOT_ROOT="${PCL_PILOT_ROOT}" \
  sh "${repo_root}/scripts/run_shared_prompt_control_pilot.sh"

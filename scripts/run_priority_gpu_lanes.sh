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

mkdir -p "${worker_root}" "${profile_root}" "${log_root}" "${lock_root}"

gpu_point_ready() {
  local gpu_index="$1"
  python3 - "${gpu_index}" <<'PY'
import subprocess
import sys

gpu_index = int(sys.argv[1])
query = subprocess.run(
    [
        "nvidia-smi",
        f"--id={gpu_index}",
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

prefetch_model() {
  local python_executable="$1"
  local model_id="$2"
  (
    flock -x 8
    CUDA_VISIBLE_DEVICES="" \
    HF_HUB_DISABLE_XET=1 \
    HF_HUB_ENABLE_HF_TRANSFER=0 \
    PYTHONNOUSERSITE=1 \
      "${python_executable}" - "${model_id}" <<'PY'
import sys
from huggingface_hub import snapshot_download

snapshot_download(repo_id=sys.argv[1])
PY
  ) 8>"${lock_root}/model-download.lock"
}

run_lane() {
  local gpu_index="$1"
  local model_id="$2"
  local environment_name="$3"
  local model_slug="$4"
  local python_executable="${PCL_PILOT_ROOT}/envs/${environment_name}/bin/python"
  local lane_log="${log_root}/priority_gpu${gpu_index}_${model_slug}_20260827.log"
  local shard_dir="${worker_root}/${model_slug}"

  exec >>"${lane_log}" 2>&1
  echo "lane_started gpu=${gpu_index} model=${model_id}"

  if [[ ! -x "${python_executable}" ]]; then
    echo "lane_failed reason=model_environment_unavailable"
    return 2
  fi

  prefetch_model "${python_executable}" "${model_id}" || {
    echo "lane_failed reason=model_download_failed"
    return 2
  }
  echo "model_ready"

  while ! gpu_point_ready "${gpu_index}"; do
    echo "waiting_for_safe_memory_and_utilization"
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
        echo "lane_failed reason=profile_process_failed"
        exit 2
      }

    "${python_executable}" - "${profile_root}/${model_slug}/profile.json" <<'PY'
import json
import pathlib
import sys

profile = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
raise SystemExit(0 if profile.get("eligible") is True else 2)
PY
    if [[ $? -ne 0 ]]; then
      echo "lane_failed reason=profile_ineligible"
      exit 2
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
    PCL_PILOT_MICROBATCH_PARALLELISM=2 \
      "${python_executable}" -m promptcontrollab diagnose prompt-control \
      --spec "${spec_path}" \
      --out "${out_dir}"
    worker_status=$?
    echo "worker_exited status=${worker_status}"
    exit "${worker_status}"
  ) 9>"${lock_root}/gpu-${gpu_index}.lock"
}

run_lane 1 "ibm-granite/granite-4.1-8b" "granite" "granite" &
lane_one=$!
run_lane 2 "mistralai/Ministral-3-8B-Instruct-2512-BF16" "ministral" "ministral" &
lane_two=$!
run_lane 3 "Qwen/Qwen3.5-9B" "qwen35" "qwen35" &
lane_three=$!

wait "${lane_one}" || true
wait "${lane_two}" || true
wait "${lane_three}" || true

echo "priority_lanes_finished; returning control to the shared supervisor" \
  >>"${log_root}/priority_gpu_lanes_20260827.log"
exec env PCL_PILOT_ROOT="${PCL_PILOT_ROOT}" \
  sh "${repo_root}/scripts/run_shared_prompt_control_pilot.sh"

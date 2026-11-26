#!/usr/bin/env bash
# Per-instance labels and observed-coordinate Y references; one world per scene.
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
cwl_python=${CAUPANO_QWEN_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python}
cwl_module=qwen_edit_pano.world_pipeline.completion.referenced_world_state
cwl_stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
cwl_log_dir=qwen_edit_pano/outputs/launch_logs
mkdir -p "$cwl_log_dir"
cwl_log=$(mktemp "$cwl_log_dir/referenced_world_${cwl_stamp}_XXXXXX.log")
cwl_run_token=${cwl_log##*/referenced_world_}
cwl_run_token=${cwl_run_token%.log}
exec > >(tee -a "$cwl_log") 2>&1
cwl_phase=arguments
cwl_root=''
cwl_generation_status=not_started
cwl_report_status=not_started
cwl_finish() {
  cwl_exit=$?
  trap - EXIT
  printf 'phase=%s exit_status=%s output=%s\nlaunch_log=%s\ngeneration_exit=%s report_exit=%s\n' \
    "$cwl_phase" "$cwl_exit" "$cwl_root" "$cwl_log" "$cwl_generation_status" "$cwl_report_status"
  printf 'phase=%s\nexit_status=%s\noutput=%s\ngeneration_exit=%s\nreport_exit=%s\n' \
    "$cwl_phase" "$cwl_exit" "$cwl_root" "$cwl_generation_status" "$cwl_report_status" > "$cwl_log.status"
  exit "$cwl_exit"
}
trap cwl_finish EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/caupano_single_world_mpl
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cwl_action=${1:-run}
case "$cwl_action" in
  run|prepare)
    [[ $# -le 4 ]] || { echo 'Usage: complete_referenced_world.sh run|prepare [NEW_ROOT [OBSERVATION_SUITE [COMPARISON_SUITE]]]' >&2; exit 2; }
    cwl_root=${2:-qwen_edit_pano/outputs/referenced_world_completion_${cwl_run_token}}
    cwl_source=${3:-qwen_edit_pano/outputs/local_observation_fixed_002}
    cwl_baseline=${4:-qwen_edit_pano/outputs/surrounding_world_completion_20261108_001}
    cwl_phase=prepare
    printf 'Preparing %s; model calls have not started.\n' "$cwl_root"
    CUDA_VISIBLE_DEVICES= "$cwl_python" -m "$cwl_module" prepare --root "$cwl_root" --observations-from "$cwl_source" --compare-to "$cwl_baseline"
    ;;
  resume|report)
    [[ $# == 2 ]] || { echo 'Usage: complete_referenced_world.sh resume|report ROOT' >&2; exit 2; }
    cwl_root=$2
    ;;
  *) echo 'Actions: run, prepare, resume, report' >&2; exit 2 ;;
esac
cwl_phase=verify
CUDA_VISIBLE_DEVICES= "$cwl_python" -m "$cwl_module" check --root "$cwl_root"
if [[ $cwl_action == prepare ]]; then
  cwl_phase=prepared
  printf 'Prepared without GPU/API/model calls. Continue with:\nbash qwen_edit_pano/scripts/complete_referenced_world.sh resume %q\n' "$cwl_root"
  exit 0
fi
if [[ $cwl_action != report ]]; then
  if [[ -n ${SLURM_JOB_ID:-} ]]; then
    cwl_phase=existing_allocation
    if [[ ${CUDA_VISIBLE_DEVICES+x} && ( -z ${CUDA_VISIBLE_DEVICES} || ${CUDA_VISIBLE_DEVICES} == -1 ) ]]; then
      echo 'CUDA_VISIBLE_DEVICES explicitly hides GPUs in this allocation; run this launcher on the login node or in a GPU allocation.' >&2
      exit 2
    fi
    # Avoid a nested srun allocation in an existing GPU job.
    set +e
    "$cwl_python" -u -m "$cwl_module" generate --root "$cwl_root" 2>&1 | tee -a "$cwl_root/generate.log"
    cwl_codes=("${PIPESTATUS[@]}")
    set -e
  else
    cwl_phase=srun_launch
    command -v srun >/dev/null || { echo 'srun is unavailable in this shell; preparation succeeded but GPU execution did not start.' >&2; exit 127; }
    set +e
    srun -p "${CAUPANO_SRUN_PARTITION:-debug}" --nodelist="${CAUPANO_SRUN_NODE:-GPU3}" --nodes=1 --ntasks=1 \
      --gres=gpu:1 --cpus-per-task=4 --mem=48G --qos=normal --time=04:00:00 \
      "$cwl_python" -u -m "$cwl_module" generate --root "$cwl_root" 2>&1 | tee -a "$cwl_root/generate.log"
    cwl_codes=("${PIPESTATUS[@]}")
    set -e
  fi
  cwl_generation_status=${cwl_codes[0]}
  if [[ ${cwl_codes[1]} != 0 && $cwl_generation_status == 0 ]]; then cwl_generation_status=${cwl_codes[1]}; fi
fi
cwl_phase=report
set +e
CUDA_VISIBLE_DEVICES= "$cwl_python" -m "$cwl_module" report --root "$cwl_root" 2>&1 | tee -a "$cwl_root/report.log"
cwl_codes=("${PIPESTATUS[@]}")
set -e
cwl_report_status=${cwl_codes[0]}
if [[ ${cwl_codes[1]} != 0 && $cwl_report_status == 0 ]]; then cwl_report_status=${cwl_codes[1]}; fi
printf 'World-state page: %s/index.html\n' "$cwl_root"
if [[ $cwl_generation_status != not_started && $cwl_generation_status != 0 ]]; then
  cwl_phase=generation_or_launch_failed
  exit "$cwl_generation_status"
fi
if [[ $cwl_report_status != 0 ]]; then cwl_phase=report_incomplete; exit "$cwl_report_status"; fi
cwl_phase=complete

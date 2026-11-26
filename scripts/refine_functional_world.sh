#!/usr/bin/env bash
# E1b: fixed v1 Y/inventory; reviewed functional horizontal intents.
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
jt_python=${CAUPANO_QWEN_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python}
jt_module=qwen_edit_pano.world_pipeline.completion.functional_relation_world
jt_log_dir=qwen_edit_pano/outputs/launch_logs
mkdir -p "$jt_log_dir"
jt_stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
jt_log=$(mktemp "$jt_log_dir/functional_relation_${jt_stamp}_XXXXXX.log")
jt_token=${jt_log##*/functional_relation_}
jt_token=${jt_token%.log}
exec > >(tee -a "$jt_log") 2>&1
jt_root=''
jt_phase=arguments
jt_generation_status=not_started
jt_report_status=not_started
jt_finish() {
  jt_exit=$?
  trap - EXIT
  printf 'phase=%s exit_status=%s output=%s\nlaunch_log=%s\ngeneration_exit=%s report_exit=%s\n' \
    "$jt_phase" "$jt_exit" "$jt_root" "$jt_log" "$jt_generation_status" "$jt_report_status"
  printf 'phase=%s\nexit_status=%s\noutput=%s\ngeneration_exit=%s\nreport_exit=%s\n' \
    "$jt_phase" "$jt_exit" "$jt_root" "$jt_generation_status" "$jt_report_status" > "$jt_log.status"
  exit "$jt_exit"
}
trap jt_finish EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/caupano_single_world_mpl
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
jt_action=${1:-run}
case "$jt_action" in
  run|prepare)
    [[ $# -le 4 ]] || { echo 'Usage: refine_functional_world.sh run|prepare [NEW_ROOT [V1_WORLD_SUITE [E1_COMPARISON_OR_none]]]' >&2; exit 2; }
    jt_root=${2:-qwen_edit_pano/outputs/functional_relation_${jt_token}}
    jt_source=${3:-qwen_edit_pano/outputs/placement_validation25_20261109_153318_nb06mU/worlds}
    if [[ $# -ge 3 ]]; then
      jt_compare=${4:-none}
    else
      jt_compare=qwen_edit_pano/outputs/joint_translation_20261109_185527_1xNtuY
    fi
    jt_phase=prepare
    CUDA_VISIBLE_DEVICES= "$jt_python" -m "$jt_module" prepare --root "$jt_root" --source "$jt_source" --compare-e1 "$jt_compare"
    ;;
  resume|report)
    [[ $# == 2 ]] || { echo 'Usage: refine_functional_world.sh resume|report ROOT' >&2; exit 2; }
    jt_root=$2
    ;;
  *) echo 'Actions: run, prepare, resume, report' >&2; exit 2 ;;
esac
jt_phase=verify
CUDA_VISIBLE_DEVICES= "$jt_python" -m "$jt_module" check --root "$jt_root"
if [[ $jt_action == prepare ]]; then
  jt_phase=prepared
  printf 'Prepared without model calls. Continue:\nbash qwen_edit_pano/scripts/refine_functional_world.sh resume %q\n' "$jt_root"
  exit 0
fi
if [[ $jt_action != report ]]; then
  if [[ -n ${SLURM_JOB_ID:-} ]]; then
    jt_phase=existing_allocation
    if [[ ${CUDA_VISIBLE_DEVICES+x} && ( -z ${CUDA_VISIBLE_DEVICES} || ${CUDA_VISIBLE_DEVICES} == -1 ) ]]; then
      echo 'This allocation explicitly hides GPUs. Run from a login node or GPU allocation.' >&2; exit 2
    fi
    set +e
    "$jt_python" -u -m "$jt_module" generate --root "$jt_root" 2>&1 | tee -a "$jt_root/generate.log"
    jt_codes=("${PIPESTATUS[@]}")
    set -e
  else
    jt_phase=srun_launch
    command -v srun >/dev/null || { echo 'srun unavailable; preparation completed, GPU generation not started.' >&2; exit 127; }
    set +e
    srun -p "${CAUPANO_SRUN_PARTITION:-debug}" --nodelist="${CAUPANO_SRUN_NODE:-GPU3}" --nodes=1 --ntasks=1 \
      --gres=gpu:1 --cpus-per-task=4 --mem=48G --qos=normal --time=04:00:00 \
      "$jt_python" -u -m "$jt_module" generate --root "$jt_root" 2>&1 | tee -a "$jt_root/generate.log"
    jt_codes=("${PIPESTATUS[@]}")
    set -e
  fi
  jt_generation_status=${jt_codes[0]}
  if [[ ${jt_codes[1]} != 0 && $jt_generation_status == 0 ]]; then jt_generation_status=${jt_codes[1]}; fi
fi
jt_phase=report
set +e
CUDA_VISIBLE_DEVICES= "$jt_python" -m "$jt_module" report --root "$jt_root" 2>&1 | tee -a "$jt_root/report.log"
jt_codes=("${PIPESTATUS[@]}")
set -e
jt_report_status=${jt_codes[0]}
if [[ ${jt_codes[1]} != 0 && $jt_report_status == 0 ]]; then jt_report_status=${jt_codes[1]}; fi
printf 'Full-state comparison: %s/index.html\nNew objects, zoomed comparison: %s/report/focus.html\n' "$jt_root" "$jt_root"
if [[ $jt_generation_status != not_started && $jt_generation_status != 0 ]]; then
  jt_phase=generation_or_launch_failed
  exit "$jt_generation_status"
fi
if [[ $jt_report_status != 0 ]]; then jt_phase=report_incomplete; exit "$jt_report_status"; fi
jt_phase=complete_needs_manual_review

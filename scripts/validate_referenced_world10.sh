#!/usr/bin/env bash
# Evaluation orchestration only; the completion implementation stays frozen.
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
vr_python=${CAUPANO_QWEN_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python}
vr_module=qwen_edit_pano.world_pipeline.completion.evaluate_referenced_world
vr_stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
mkdir -p qwen_edit_pano/outputs/launch_logs
vr_log=$(mktemp "qwen_edit_pano/outputs/launch_logs/validation10_${vr_stamp}_XXXXXX.log")
vr_token=${vr_log##*/validation10_}; vr_token=${vr_token%.log}
exec > >(tee -a "$vr_log") 2>&1
vr_phase=arguments; vr_root=''
vr_finish() {
  vr_code=$?; trap - EXIT
  printf 'phase=%s exit_status=%s output=%s\nlaunch_log=%s\n' "$vr_phase" "$vr_code" "$vr_root" "$vr_log"
  printf 'phase=%s\nexit_status=%s\noutput=%s\n' "$vr_phase" "$vr_code" "$vr_root" > "$vr_log.status"
  exit "$vr_code"
}
trap vr_finish EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/caupano_single_world_mpl
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SAM3_COMPILE=0
vr_action=${1:-run}
[[ $# -le 2 ]] || { echo 'Usage: validate_referenced_world10.sh run|prepare [NEW_ROOT]; resume|report ROOT' >&2; exit 2; }
case "$vr_action" in
  run|prepare)
    vr_root=${2:-qwen_edit_pano/outputs/referenced_validation10_${vr_token}}
    vr_phase=prepare
    CUDA_VISIBLE_DEVICES= "$vr_python" -m "$vr_module" prepare --root "$vr_root"
    ;;
  resume|report)
    [[ $# == 2 ]] || { echo 'resume/report requires ROOT' >&2; exit 2; }; vr_root=$2
    CUDA_VISIBLE_DEVICES= "$vr_python" -m "$vr_module" check --root "$vr_root"
    ;;
  *) echo 'Actions: run, prepare, resume, report' >&2; exit 2 ;;
esac
if [[ $vr_action == prepare ]]; then
  vr_phase=prepared
  printf 'Prepared ten observations, no GPU/model calls. Continue with:\nbash qwen_edit_pano/scripts/validate_referenced_world10.sh resume %q\n' "$vr_root"
  exit 0
fi
if [[ $vr_action != report ]]; then
  vr_phase=observations
  set +e
  if [[ -n ${SLURM_JOB_ID:-} ]]; then
    bash qwen_edit_pano/scripts/local_observation.sh local-resume "$vr_root/observations"
  else
    bash qwen_edit_pano/scripts/local_observation.sh resume "${CAUPANO_SRUN_NODE:-GPU3}" "$vr_root/observations"
  fi
  vr_observation_code=$?
  set -e
  if [[ $vr_observation_code != 0 ]]; then
    CUDA_VISIBLE_DEVICES= "$vr_python" -m "$vr_module" report --root "$vr_root"
    echo 'Observation failure retained in the ten-view denominator; no replacement images or fabricated states.' >&2
    exit "$vr_observation_code"
  fi
  vr_phase=observed_baseline
  CUDA_VISIBLE_DEVICES= "$vr_python" -m "$vr_module" baseline --root "$vr_root"
  vr_phase=completion
  set +e
  if [[ -f $vr_root/worlds/referenced_world_run.json ]]; then
    bash qwen_edit_pano/scripts/complete_referenced_world.sh resume "$vr_root/worlds"
  else
    bash qwen_edit_pano/scripts/complete_referenced_world.sh run "$vr_root/worlds" "$vr_root/observations" "$vr_root/observed_baseline"
  fi
  vr_completion_code=$?
  set -e
else
  vr_completion_code=0
fi
vr_phase=report
CUDA_VISIBLE_DEVICES= "$vr_python" -m "$vr_module" report --root "$vr_root"
printf 'Ten-view evaluation: %s/index.html\n' "$vr_root"
if [[ $vr_completion_code != 0 ]]; then vr_phase=completion_incomplete; exit "$vr_completion_code"; fi
vr_phase=complete

#!/usr/bin/env bash
# One RGB/frozen O -> one world. User chooses the GPU node; no observation rerun.
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
scm_python=${CAUPANO_QWEN_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python}
scm_model=qwen_edit_pano.world_pipeline.completion.functional_pano_world_v11_2
scm_reporter=qwen_edit_pano.world_pipeline.completion.functional_pano_reporting_v11_2
if [[ $# -lt 2 ]]; then
  echo 'Usage: complete_functional_pano_world_v11_2.sh run MODEL_ROOT REPORT_ROOT --observations-from SOURCE [--scene-plan FILE --subset dev|heldout|all]'
  echo '       complete_functional_pano_world_v11_2.sh repair NEW_MODEL_ROOT NEW_REPORT_ROOT --repair-from V11_ROOT'
  echo '       complete_functional_pano_world_v11_2.sh prepare MODEL_ROOT --observations-from SOURCE [--scene ID ...]'
  echo '       complete_functional_pano_world_v11_2.sh resume|report MODEL_ROOT REPORT_ROOT'
  echo '       complete_functional_pano_world_v11_2.sh check|status MODEL_ROOT'
  echo 'Outside a Slurm allocation, run/resume require your CAUPANO_SRUN_NODE.'
  exit 2
fi
scm_action=$1
scm_root=$2
shift 2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/caupano_v11_2_mpl
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
case "$scm_action" in
  prepare)
    CUDA_VISIBLE_DEVICES= "$scm_python" -m "$scm_model" prepare --root "$scm_root" "$@"
    exit $?
    ;;
  check|status)
    [[ $# == 0 ]] || { echo 'check/status take MODEL_ROOT only' >&2; exit 2; }
    CUDA_VISIBLE_DEVICES= "$scm_python" -m "$scm_model" "$scm_action" --root "$scm_root"
    exit $?
    ;;
  run|repair|resume|report)
    [[ $# -ge 1 ]] || { echo 'run/repair/resume/report require REPORT_ROOT' >&2; exit 2; }
    scm_report_root=$1
    shift
    ;;
  *) echo 'Actions: run, repair, prepare, resume, check, status, report' >&2; exit 2 ;;
esac
if [[ $scm_action == report ]]; then
  [[ $# == 0 ]] || { echo 'report takes MODEL_ROOT REPORT_ROOT only' >&2; exit 2; }
  CUDA_VISIBLE_DEVICES= "$scm_python" -m "$scm_reporter" report --root "$scm_root" --output "$scm_report_root"
  exit $?
fi
if [[ -z ${SLURM_JOB_ID:-} ]]; then
  : "${CAUPANO_SRUN_NODE:?Set CAUPANO_SRUN_NODE to your chosen GPU node before run/resume}"
fi
if [[ $scm_action == repair ]]; then
  CUDA_VISIBLE_DEVICES= "$scm_python" -m "$scm_model" repair-prepare --root "$scm_root" "$@"
elif [[ $scm_action == run ]]; then
  CUDA_VISIBLE_DEVICES= "$scm_python" -m "$scm_model" prepare --root "$scm_root" "$@"
else
  [[ $# == 0 ]] || { echo 'resume takes MODEL_ROOT REPORT_ROOT only' >&2; exit 2; }
fi
CUDA_VISIBLE_DEVICES= "$scm_python" -m "$scm_model" check --root "$scm_root"
scm_command=("$scm_python" -u -m "$scm_reporter" generate-report --root "$scm_root" --output "$scm_report_root")
if [[ -n ${SLURM_JOB_ID:-} ]]; then
  "${scm_command[@]}" </dev/null 2>&1 | tee -a "$scm_root/generate_and_report.log"
else
  srun --input=none -p "${CAUPANO_SRUN_PARTITION:-debug}" --nodelist="$CAUPANO_SRUN_NODE" \
    --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=4 --mem=48G --qos=normal \
    --time="${CAUPANO_SRUN_TIME:-04:00:00}" \
    "${scm_command[@]}" </dev/null 2>&1 | tee -a "$scm_root/generate_and_report.log"
fi

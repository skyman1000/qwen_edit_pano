#!/usr/bin/env bash
# Keep generation and reporting on the same node and in the same process.
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
scm_python=${CAUPANO_QWEN_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python}
scm_model=qwen_edit_pano.world_pipeline.completion.functional_pano_world_v6
scm_reporter=qwen_edit_pano.world_pipeline.completion.functional_pano_reporting_v1
if [[ $# -lt 3 ]]; then
  echo 'Usage: complete_anchored_scm_world_v6_fixed.sh report|resume MODEL_ROOT REPORT_ROOT'
  echo '       complete_anchored_scm_world_v6_fixed.sh run NEW_MODEL_ROOT NEW_REPORT_ROOT --observations-from SOURCE [--scene ID]'
  exit 2
fi
scm_action=$1
scm_root=$2
scm_report_root=$3
shift 3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/caupano_consistent_report_mpl
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
case "$scm_action" in
  report)
    [[ $# == 0 ]] || { echo 'report takes only MODEL_ROOT REPORT_ROOT' >&2; exit 2; }
    CUDA_VISIBLE_DEVICES= "$scm_python" -m "$scm_reporter" report --root "$scm_root" --output "$scm_report_root"
    exit $?
    ;;
  run)
    CUDA_VISIBLE_DEVICES= "$scm_python" -m "$scm_model" prepare --root "$scm_root" "$@"
    ;;
  resume)
    [[ $# == 0 ]] || { echo 'resume takes only MODEL_ROOT REPORT_ROOT' >&2; exit 2; }
    ;;
  *) echo 'Actions: report, run, resume' >&2; exit 2 ;;
esac
CUDA_VISIBLE_DEVICES= "$scm_python" -m "$scm_model" check --root "$scm_root"
scm_command=("$scm_python" -u -m "$scm_reporter" generate-report --root "$scm_root" --output "$scm_report_root")
if [[ -n ${SLURM_JOB_ID:-} ]]; then
  "${scm_command[@]}" </dev/null 2>&1 | tee -a "$scm_root/generate_and_report.log"
else
  srun --input=none -p "${CAUPANO_SRUN_PARTITION:-debug}" --nodelist="${CAUPANO_SRUN_NODE:-GPU3}" \
    --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=4 --mem=48G --qos=normal \
    --time="${CAUPANO_SRUN_TIME:-04:00:00}" \
    "${scm_command[@]}" </dev/null 2>&1 | tee -a "$scm_root/generate_and_report.log"
fi

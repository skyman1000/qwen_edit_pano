#!/usr/bin/env bash
# Independent version. GPU/model inference is started only by run/resume.
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
scm_python=${CAUPANO_QWEN_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python}
scm_module=qwen_edit_pano.world_pipeline.completion.anchored_scm_world_v2
scm_action=${1:-help}
if [[ $# -lt 2 ]]; then
  echo 'Usage: complete_anchored_scm_world_v2.sh run|prepare NEW_ROOT --observations-from SOURCE [--scene ID ...]'
  echo '       complete_anchored_scm_world_v2.sh resume|report|status|check ROOT'
  echo '       complete_anchored_scm_world_v2.sh recover NEW_ROOT --recover-from OLD_ROOT [--scene ID ...]'
  echo '       complete_anchored_scm_world_v2.sh intervene NEW_ROOT --factual-root ROOT --scene ID --do-file JSON'
  exit 2
fi
scm_root=$2
shift 2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/caupano_anchored_scm_v2_mpl
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
case "$scm_action" in
  run|prepare)
    CUDA_VISIBLE_DEVICES= "$scm_python" -m "$scm_module" prepare --root "$scm_root" "$@"
    if [[ "$scm_action" == prepare ]]; then exit 0; fi
    ;;
  intervene|recover)
    CUDA_VISIBLE_DEVICES= "$scm_python" -m "$scm_module" "$scm_action" --root "$scm_root" "$@"
    exit 0
    ;;
  status|check|report)
    CUDA_VISIBLE_DEVICES= "$scm_python" -m "$scm_module" "$scm_action" --root "$scm_root" "$@"
    exit $?
    ;;
  resume)
    [[ $# == 0 ]] || { echo 'resume takes only ROOT' >&2; exit 2; }
    ;;
  *) echo 'Actions: run, prepare, resume, report, status, check, recover, intervene' >&2; exit 2 ;;
esac
CUDA_VISIBLE_DEVICES= "$scm_python" -m "$scm_module" check --root "$scm_root"
set +e
if [[ -n ${SLURM_JOB_ID:-} ]]; then
  "$scm_python" -u -m "$scm_module" generate --root "$scm_root" </dev/null 2>&1 | tee -a "$scm_root/generate.log"
  scm_codes=("${PIPESTATUS[@]}")
else
  srun --input=none -p "${CAUPANO_SRUN_PARTITION:-debug}" --nodelist="${CAUPANO_SRUN_NODE:-GPU3}" \
    --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=4 --mem=48G --qos=normal --time="${CAUPANO_SRUN_TIME:-04:00:00}" \
    "$scm_python" -u -m "$scm_module" generate --root "$scm_root" </dev/null 2>&1 | tee -a "$scm_root/generate.log"
  scm_codes=("${PIPESTATUS[@]}")
fi
scm_generation=${scm_codes[0]}
if [[ ${scm_codes[1]} != 0 && $scm_generation == 0 ]]; then scm_generation=${scm_codes[1]}; fi
CUDA_VISIBLE_DEVICES= "$scm_python" -m "$scm_module" report --root "$scm_root" 2>&1 | tee -a "$scm_root/report.log"
scm_codes=("${PIPESTATUS[@]}")
scm_report=${scm_codes[0]}
if [[ ${scm_codes[1]} != 0 && $scm_report == 0 ]]; then scm_report=${scm_codes[1]}; fi
printf 'World-state gallery: %s/index.html\ngeneration_exit=%s report_exit=%s\n' "$scm_root" "$scm_generation" "$scm_report"
if [[ $scm_generation != 0 ]]; then exit "$scm_generation"; fi
exit "$scm_report"

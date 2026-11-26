#!/usr/bin/env bash
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
fbf_python=${CAUPANO_QWEN_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python}
fbf_module=qwen_edit_pano.world_pipeline.completion.functional_binding_fix
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/caupano_single_world_mpl
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
case ${1:-} in
  run|prepare)
    [[ $# == 3 ]] || { echo 'Usage: functional_binding_fix.sh run|prepare NEW_ROOT OBSERVATION_SUITE' >&2; exit 2; }
    fbf_root=$2
    CUDA_VISIBLE_DEVICES= "$fbf_python" -m "$fbf_module" prepare --root "$fbf_root" --observations-from "$3"
    [[ $1 == run ]] || exit 0
    ;;
  resume|report)
    [[ $# == 2 ]] || { echo 'Usage: functional_binding_fix.sh resume|report ROOT' >&2; exit 2; }
    fbf_root=$2
    CUDA_VISIBLE_DEVICES= "$fbf_python" -m "$fbf_module" check --root "$fbf_root"
    if [[ $1 == report ]]; then CUDA_VISIBLE_DEVICES= "$fbf_python" -m "$fbf_module" report --root "$fbf_root"; exit; fi
    ;;
  *) echo 'Usage: functional_binding_fix.sh run|prepare NEW_ROOT OBSERVATION_SUITE; resume|report ROOT' >&2; exit 2 ;;
esac
fbf_status=0
if ! "$fbf_python" -u -m "$fbf_module" generate --root "$fbf_root" 2>&1 | tee -a "$fbf_root/generate.log"; then fbf_status=1; fi
if ! CUDA_VISIBLE_DEVICES= "$fbf_python" -m "$fbf_module" report --root "$fbf_root" 2>&1 | tee -a "$fbf_root/report.log"; then fbf_status=1; fi
echo "Functional world binding fix: $fbf_root/index.html (exit_status=$fbf_status)"
exit "$fbf_status"

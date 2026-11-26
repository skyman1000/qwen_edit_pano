#!/usr/bin/env bash
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
fsv2_python=${CAUPANO_QWEN_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python}
fsv2_module=qwen_edit_pano.world_pipeline.completion.functional_single_world_v2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/caupano_single_world_mpl
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
case ${1:-} in
  run|prepare)
    [[ $# == 3 ]] || { echo 'Usage: functional_single_world_v2.sh run|prepare NEW_ROOT OBSERVATION_SUITE' >&2; exit 2; }
    fsv2_root=$2
    CUDA_VISIBLE_DEVICES= "$fsv2_python" -m "$fsv2_module" prepare --root "$fsv2_root" --observations-from "$3"
    [[ $1 == run ]] || exit 0
    ;;
  resume|report)
    [[ $# == 2 ]] || { echo 'Usage: functional_single_world_v2.sh resume|report ROOT' >&2; exit 2; }
    fsv2_root=$2
    CUDA_VISIBLE_DEVICES= "$fsv2_python" -m "$fsv2_module" check --root "$fsv2_root"
    if [[ $1 == report ]]; then CUDA_VISIBLE_DEVICES= "$fsv2_python" -m "$fsv2_module" report --root "$fsv2_root"; exit; fi
    ;;
  *) echo 'Usage: functional_single_world_v2.sh run|prepare NEW_ROOT OBSERVATION_SUITE; resume|report ROOT' >&2; exit 2 ;;
esac
fsv2_status=0
if ! "$fsv2_python" -u -m "$fsv2_module" generate --root "$fsv2_root" 2>&1 | tee -a "$fsv2_root/generate.log"; then fsv2_status=1; fi
if ! CUDA_VISIBLE_DEVICES= "$fsv2_python" -m "$fsv2_module" report --root "$fsv2_root" 2>&1 | tee -a "$fsv2_root/report.log"; then fsv2_status=1; fi
echo "Functional single world v2: $fsv2_root/index.html (exit_status=$fsv2_status)"
exit "$fsv2_status"

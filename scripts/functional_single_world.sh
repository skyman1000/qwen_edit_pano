#!/usr/bin/env bash
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
fs_python=${CAUPANO_QWEN_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python}
fs_module=qwen_edit_pano.world_pipeline.completion.functional_single_world
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/caupano_single_world_mpl
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
case ${1:-} in
  run|prepare)
    [[ $# == 3 ]] || { echo 'Usage: functional_single_world.sh run|prepare NEW_ROOT OBSERVATION_SUITE' >&2; exit 2; }
    fs_root=$2
    CUDA_VISIBLE_DEVICES= "$fs_python" -m "$fs_module" prepare --root "$fs_root" --observations-from "$3"
    [[ $1 == run ]] || exit 0
    ;;
  resume|report)
    [[ $# == 2 ]] || { echo 'Usage: functional_single_world.sh resume|report ROOT' >&2; exit 2; }
    fs_root=$2
    CUDA_VISIBLE_DEVICES= "$fs_python" -m "$fs_module" check --root "$fs_root"
    if [[ $1 == report ]]; then CUDA_VISIBLE_DEVICES= "$fs_python" -m "$fs_module" report --root "$fs_root"; exit; fi
    ;;
  *) echo 'Usage: functional_single_world.sh run|prepare NEW_ROOT OBSERVATION_SUITE; resume|report ROOT' >&2; exit 2 ;;
esac
fs_status=0
if ! "$fs_python" -u -m "$fs_module" generate --root "$fs_root" 2>&1 | tee -a "$fs_root/generate.log"; then fs_status=1; fi
if ! CUDA_VISIBLE_DEVICES= "$fs_python" -m "$fs_module" report --root "$fs_root" 2>&1 | tee -a "$fs_root/report.log"; then fs_status=1; fi
echo "Functional single world: $fs_root/index.html (exit_status=$fs_status)"
exit "$fs_status"

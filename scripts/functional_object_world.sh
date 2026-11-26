#!/usr/bin/env bash
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
fow_python=${CAUPANO_QWEN_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python}
fow_module=qwen_edit_pano.world_pipeline.completion.functional_object_world
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/caupano_single_world_mpl
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fow_mode=${1:-}
case $fow_mode in
  run|prepare|replay)
    [[ $# == 3 ]] || { echo 'Usage: functional_object_world.sh run|prepare|replay NEW_ROOT SOURCE_SUITE' >&2; exit 2; }
    fow_root=$2
    CUDA_VISIBLE_DEVICES= "$fow_python" -m "$fow_module" prepare --root "$fow_root" --observations-from "$3"
    [[ $fow_mode != prepare ]] || exit 0
    ;;
  report)
    [[ $# == 2 ]] || exit 2
    CUDA_VISIBLE_DEVICES= "$fow_python" -m "$fow_module" report --root "$2"
    exit
    ;;
  *) echo 'Usage: functional_object_world.sh run|prepare|replay NEW_ROOT SOURCE_SUITE; report ROOT' >&2; exit 2 ;;
esac
fow_status=0
if [[ $fow_mode == replay ]]; then
  if ! CUDA_VISIBLE_DEVICES= "$fow_python" -u -m "$fow_module" generate --root "$fow_root" --no-model-calls 2>&1 | tee "$fow_root/generate.log"; then fow_status=1; fi
else
  if ! "$fow_python" -u -m "$fow_module" generate --root "$fow_root" 2>&1 | tee "$fow_root/generate.log"; then fow_status=1; fi
fi
if ! CUDA_VISIBLE_DEVICES= "$fow_python" -m "$fow_module" report --root "$fow_root" 2>&1 | tee "$fow_root/report.log"; then fow_status=1; fi
echo "Functional object world: $fow_root/index.html (exit_status=$fow_status)"
exit "$fow_status"

#!/usr/bin/env bash
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
fps_python=${CAUPANO_QWEN_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python}
fps_module=qwen_edit_pano.world_pipeline.completion.functional_program_slots
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/caupano_single_world_mpl
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
case ${1:-} in
  run|prepare)
    [[ $# == 3 ]] || { echo 'Usage: functional_program_slots.sh run|prepare NEW_ROOT SOURCE_SUITE' >&2; exit 2; }
    fps_root=$2
    CUDA_VISIBLE_DEVICES= "$fps_python" -m "$fps_module" prepare --root "$fps_root" --observations-from "$3"
    [[ $1 == run ]] || exit 0
    ;;
  resume|report)
    [[ $# == 2 ]] || { echo 'Usage: functional_program_slots.sh resume|report ROOT' >&2; exit 2; }
    fps_root=$2
    CUDA_VISIBLE_DEVICES= "$fps_python" -m "$fps_module" check --root "$fps_root"
    if [[ $1 == report ]]; then CUDA_VISIBLE_DEVICES= "$fps_python" -m "$fps_module" report --root "$fps_root"; exit; fi
    ;;
  *) echo 'Usage: functional_program_slots.sh run|prepare NEW_ROOT SOURCE_SUITE; resume|report ROOT' >&2; exit 2 ;;
esac
fps_status=0
if ! "$fps_python" -u -m "$fps_module" generate --root "$fps_root" 2>&1 | tee -a "$fps_root/generate.log"; then fps_status=1; fi
if ! CUDA_VISIBLE_DEVICES= "$fps_python" -m "$fps_module" report --root "$fps_root" 2>&1 | tee -a "$fps_root/report.log"; then fps_status=1; fi
echo "Functional program slots: $fps_root/index.html (exit_status=$fps_status)"
exit "$fps_status"

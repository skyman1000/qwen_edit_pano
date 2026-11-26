#!/usr/bin/env bash
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
cws_python=${CAUPANO_QWEN_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python}
cws_module=qwen_edit_pano.world_pipeline.completion.flat_world_state
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/caupano_single_world_mpl
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
case ${1:-} in
 run|prepare)
  [[ $# == 4 ]] || { echo 'Usage: complete_world_state.sh run|prepare NEW_ROOT OBSERVATION_SUITE COMPARISON_SUITE' >&2; exit 2; }
  cws_root=$2
  CUDA_VISIBLE_DEVICES= "$cws_python" -m "$cws_module" prepare --root "$cws_root" --observations-from "$3" --compare-to "$4"
  [[ $1 == run ]] || exit 0
  ;;
 report)
  [[ $# == 2 ]] || exit 2
  CUDA_VISIBLE_DEVICES= "$cws_python" -m "$cws_module" report --root "$2"
  exit
  ;;
 *) echo 'Usage: complete_world_state.sh run|prepare NEW_ROOT OBSERVATION_SUITE COMPARISON_SUITE; report ROOT' >&2; exit 2 ;;
esac
cws_status=0
if ! "$cws_python" -u -m "$cws_module" generate --root "$cws_root" 2>&1 | tee "$cws_root/generate.log"; then cws_status=1; fi
if ! CUDA_VISIBLE_DEVICES= "$cws_python" -m "$cws_module" report --root "$cws_root" 2>&1 | tee "$cws_root/report.log"; then cws_status=1; fi
echo "Panoramic object world state: $cws_root/index.html (exit_status=$cws_status)"
exit "$cws_status"

#!/usr/bin/env bash
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
fcw_python=${CAUPANO_QWEN_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python}
fcw_module=qwen_edit_pano.world_pipeline.completion.functional_configuration_world
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/caupano_single_world_mpl
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
case ${1:-} in
 run|prepare)
  [[ $# == 4 ]] || { echo 'Usage: functional_configuration_world.sh run|prepare NEW_ROOT OBSERVATION_SUITE BASELINE_SUITE' >&2; exit 2; }
  fcw_root=$2
  CUDA_VISIBLE_DEVICES= "$fcw_python" -m "$fcw_module" prepare --root "$fcw_root" --observations-from "$3" --compare-to "$4"
  [[ $1 == run ]] || exit 0
  ;;
 report)
  [[ $# == 2 ]] || exit 2
  CUDA_VISIBLE_DEVICES= "$fcw_python" -m "$fcw_module" report --root "$2"
  exit
  ;;
 *) echo 'Usage: functional_configuration_world.sh run|prepare NEW_ROOT OBSERVATION_SUITE BASELINE_SUITE; report ROOT' >&2; exit 2 ;;
esac
fcw_status=0
if ! "$fcw_python" -u -m "$fcw_module" generate --root "$fcw_root" 2>&1 | tee "$fcw_root/generate.log"; then fcw_status=1; fi
if ! CUDA_VISIBLE_DEVICES= "$fcw_python" -m "$fcw_module" report --root "$fcw_root" 2>&1 | tee "$fcw_root/report.log"; then fcw_status=1; fi
echo "Functional configuration world: $fcw_root/index.html (exit_status=$fcw_status)"
exit "$fcw_status"

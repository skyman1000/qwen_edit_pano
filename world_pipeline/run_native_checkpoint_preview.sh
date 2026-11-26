#!/usr/bin/env bash
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
module=checkpoint_preview
if [[ "${1:-}" == --cube ]]; then
  module=cube_preview
  shift
fi
exec /data-nfs/gpu1-2/u13529658780/.conda/envs/qwen360/bin/python -u \
  -m "qwen_edit_pano.world_pipeline.native_gt_region.$module" "$@"

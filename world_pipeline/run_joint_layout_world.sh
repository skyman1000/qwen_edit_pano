#!/usr/bin/env bash
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
joint_python=/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen360/bin/python
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
joint_stage="${1:-check}"
if (($#)); then shift; fi
case "$joint_stage" in
  prepare) exec "$joint_python" -u -m qwen_edit_pano.world_pipeline.joint_layout_world.data "$@" ;;
  check|smoke) exec "$joint_python" -u -m qwen_edit_pano.world_pipeline.joint_layout_world.run --stage "$joint_stage" "$@" ;;
  train) exec "$joint_python" -u -m qwen_edit_pano.world_pipeline.joint_layout_world.run "$@" ;;
  infer-native) exec "$joint_python" -u -m qwen_edit_pano.world_pipeline.joint_layout_world.inference --arm native "$@" ;;
  infer-joint) exec "$joint_python" -u -m qwen_edit_pano.world_pipeline.joint_layout_world.inference --arm joint "$@" ;;
  compare-A) exec "$joint_python" -u -m qwen_edit_pano.world_pipeline.joint_layout_world.compare_a "$@" ;;
  *) echo 'Usage: bash run_joint_layout_world.sh prepare|check|smoke|train|infer-native|infer-joint|compare-A [options]' >&2; exit 2 ;;
esac

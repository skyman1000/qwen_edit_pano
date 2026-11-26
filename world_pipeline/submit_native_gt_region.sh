#!/usr/bin/env bash
#SBATCH --job-name=native-gt-region
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --qos=normal
#SBATCH --time=1-00:00:00
#SBATCH --open-mode=append
#SBATCH --chdir=/data-nfs/gpu1-2/u13529658780/DIT360
#SBATCH --output=/data-nfs/gpu1-2/u13529658780/DIT360/native-gt-region_%j.log

set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
native_steps="${1:-2000}"
native_stage="${2:-all}"
native_py=/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen360/bin/python
native_module=qwen_edit_pano.world_pipeline.native_gt_region
if [[ ! "$native_steps" =~ ^[1-9][0-9]*$ ]]; then echo 'Steps must be positive' >&2; exit 2; fi
case "$native_stage" in all|smoke|train|cache) ;; *) echo 'Stage: all / smoke / cache / train' >&2; exit 2;; esac
native_launch() { "$native_py" -m torch.distributed.run --standalone --nproc_per_node=2 -m "$@"; }
if [[ "$native_stage" == all || "$native_stage" == smoke ]]; then
  native_launch "$native_module.cache" --smoke
  native_launch "$native_module.train" --smoke --steps 2 --save-every 2 \
    --output qwen_edit_pano/outputs/native_gt_region_fixed_v1/smoke
fi
if [[ "$native_stage" == all || "$native_stage" == cache ]]; then
  native_launch "$native_module.cache"
fi
if [[ "$native_stage" == all || "$native_stage" == train ]]; then
  native_launch "$native_module.train" --steps "$native_steps"
fi

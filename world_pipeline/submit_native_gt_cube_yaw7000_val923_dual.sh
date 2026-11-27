#!/usr/bin/env bash
#SBATCH --job-name=cube-yaw7000-val923
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=384G
#SBATCH --qos=normal
#SBATCH --time=3-00:00:00
#SBATCH --chdir=/data-nfs/gpu1-2/u13529658780/DIT360
#SBATCH --output=/data-nfs/gpu1-2/u13529658780/DIT360/cube-yaw7000-val923_%j.log

set -euo pipefail
runner=qwen_edit_pano/world_pipeline/submit_native_gt_region_val923.sh
output=qwen_edit_pano/outputs/native_gt_region_cube_yaw_step007000_val923_v1
checkpoint=qwen_edit_pano/outputs/native_gt_region_cube05_yaw05_step1849_v1/train/checkpoint-step007000
entity_source=qwen_edit_pano/outputs/native_gt_region_step004400_val923_v1/predicted/shards3

mkdir -p "$output"
# The shared lock needs a readable descriptor on NFS. Exclusive mode also
# uses this descriptor, so open it read/write.
exec 9<>"$output/RUN.lock"
predicted="$output/predicted"
merge_completed() (
  flock 8
  if [[ -f "$predicted/shard0/COMPLETE.json" && -f "$predicted/shard1/COMPLETE.json" ]]; then
    if [[ ! -f "$predicted/SHARDED_COMPLETE.json" ]]; then
      CUDA_VISIBLE_DEVICES= bash "$runner" predicted --output "$output" --shards 2 --stage merge
      test -f "$predicted/SHARDED_COMPLETE.json"
    fi
  else
    printf 'Manifest merge will run when both shards are complete.\n'
  fi
) 8>"$output/MERGE.lock"

if (( $# )); then
  if [[ $# != 2 || "$1" != --shard || "$2" != [01] ]]; then
    printf 'Usage: %s [--shard 0|1]\n' "$0" >&2
    exit 2
  fi
  shard="$2"
  flock -s -n 9
  bash "$runner" predicted --output "$output" --checkpoint "$checkpoint" \
    --shards 2 --shard "$shard" --reuse-entities-from "$entity_source"
  test -f "$predicted/shard$shard/COMPLETE.json"
  merge_completed
  exit
fi

flock -n 9
srun --unbuffered --kill-on-bad-exit=1 --ntasks=2 --gpus-per-task=1 --gpu-bind=single:1 \
  bash -c 'exec bash "$1" predicted --output "$2" --checkpoint "$3" --shards 2 --shard "$SLURM_PROCID" --reuse-entities-from "$4"' \
  _ "$runner" "$output" "$checkpoint" "$entity_source"

merge_completed
test -f "$predicted/SHARDED_COMPLETE.json"

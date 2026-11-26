#!/usr/bin/env bash
# Submit two sequential resumes: latest -> 6000 -> 10000.
# Each uses the existing two-GPU three-day job and restores optimizer state.
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360

native_continue_first="$(sbatch --parsable --nodelist=GPU4 "$@" --job-name=native-gt-6000 \
  qwen_edit_pano/world_pipeline/submit_native_gt_fast.sh 6000)"
native_continue_first_id="${native_continue_first%%;*}"
printf 'Resume to total step6000: %s\n' "$native_continue_first"

native_continue_second="$(sbatch --parsable --nodelist=GPU4 "$@" \
  --dependency="afterok:${native_continue_first_id}" --job-name=native-gt-10000 \
  qwen_edit_pano/world_pipeline/submit_native_gt_fast.sh 10000)"
printf 'Resume to total step10000 after first job succeeds: %s\n' "$native_continue_second"

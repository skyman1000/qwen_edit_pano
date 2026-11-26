#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

if [[ $# != 2 ]]; then
  echo 'Usage: run_observed_functional_pano_v6_17.sh OBSERVATION_RUN WORLD_RUN' >&2
  echo 'Set CAUPANO_SRUN_NODE or run inside a Slurm GPU job.' >&2
  exit 2
fi

observation_run=$1
world_run=$2
observer=qwen_edit_pano/scripts/local_observation.sh
completion=qwen_edit_pano/scripts/validate_functional_pano_v6_17.sh
python_exec=${CAUPANO_QWEN_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python}
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/caupano_v6_17_mpl}

if [[ -e $world_run ]]; then
  # Only resume a world prepared from this observation suite.
  CUDA_VISIBLE_DEVICES= "$python_exec" - "$observation_run" "$world_run" <<'PY'
from pathlib import Path
import sys

from qwen_edit_pano.world_pipeline.common import read
from qwen_edit_pano.world_pipeline.completion import functional_pano_world_v6_17 as world

source, target = (Path(arg).resolve() for arg in sys.argv[1:])
expected = {item["id"]: source / "scenes" / item["id"] / "observation"
            for item in read(source / "suite.json")["scenes"]}
bindings = read(target / world.base.META)["observation_bindings"]
actual = {item["scene"]: Path(item["source"]).resolve()
          for item in bindings if item["source"]}
if actual != expected or (target / world.ANSWERS).exists():
    raise SystemExit("The world run is not bound to this observation suite for fresh completion.")
PY
else
  if [[ -n ${SLURM_JOB_ID:-} ]]; then
    bash "$observer" local-resume "$observation_run"
  else
    : "${CAUPANO_SRUN_NODE:?Set CAUPANO_SRUN_NODE to your chosen GPU node}"
    bash "$observer" resume "$CAUPANO_SRUN_NODE" "$observation_run"
  fi
  bash "$completion" prepare "$world_run" --observations-from "$observation_run"
fi
bash "$completion" resume "$world_run"

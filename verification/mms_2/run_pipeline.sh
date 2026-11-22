#!/usr/bin/env bash
# Run the VarFlExI MMS verification with the FEniCS python env and the
# FLOWUnsteady Julia project.  Usage:
#   verification/mms_2/run_pipeline.sh all
#   verification/mms_2/run_pipeline.sh coupled --levels 1,2,4,8
# Any run_mms.py mode/options are passed through (see run_mms.py --help).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
if command -v conda >/dev/null 2>&1; then
  set +u
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${FENICS_ENV:-fenics-env}"
  set -u
fi
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export FLOWUNSTEADY_PROJECT="${FLOWUNSTEADY_PROJECT:-$(cd "$ROOT/.." && pwd)}"
export JULIA_BIN="${JULIA_BIN:-julia}"
export JULIA_NUM_THREADS="${JULIA_NUM_THREADS:-8}"
export MMS_PYTHON="${MMS_PYTHON:-$(command -v python)}"

python verification/mms_2/run_mms.py "${@:-all}"

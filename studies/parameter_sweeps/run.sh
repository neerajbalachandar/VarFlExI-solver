#!/usr/bin/env bash
# Appendix A.1 parameter sweeps / convergence study.
#
#   ./run.sh                       # default sets (conv_*), one case after another
#   ./run.sh --set smoke           # pipeline test (minutes)
#   ./run.sh --set paper_dt --resume
#   ./run.sh --list | --dry-run    # any option of ../common/run_study.py
#   ./run.sh --analyse-only [--sets smoke,conv_dt]   # figures/ + tables/ from results/
#
# Everything except --analyse-only is passed to ../common/run_study.py.
# Disk: particle-field snapshots (HDF5, visualisation / optional wake_field.py only; no paper item
# reads them) are written every NSTEPS_SAVE steps in the paper target (default 500; ~0.2 kB per
# particle per snapshot, the Table 3 wake reaches ~2e5 particles). NSTEPS_SAVE=40 restores dense output.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/../common/env.sh"
cd "$HERE"
export MPLBACKEND="${MPLBACKEND:-Agg}"

# ./run.sh paper [--shard I/N --port P]   Appendix A (revision plan P5): the convergence sets
#   with observed order + GCI: conv_dt, conv_nspan, conv_pps, conv_solid_mesh. One quantity is
#   refined per set, all others stay at Table 3 (dt 1 ms, N_span 80, p 1, 50x150 plate); every set
#   reuses the shared Table 3 case conv_dt/dt_0.001 (run conv_dt first or shard so that it is done).
#   Results: results/<set>/<case>/; tables/<set>_gci.{csv,tex}, tables/<set>_qoi.{csv,tex}.
#   The former paper sweeps (paper_dt incl. the unresolved dt = 0.05 s, U dt/c = 3.3;
#   paper_nspan; paper_pps) are kept as `./run.sh paper_legacy` (old Figs. 6-9 reproduction only).
if [ "${1:-}" = "paper" ]; then
  shift
  # Wake particles farther than SPHERE_FACTOR x span (default 2.5 x 0.8 m = 2.0 m) from x = 0.5 b are
  # removed every step (FLOWUnsteady remove_particles_sphere): the wake is cut ~3 spans (20 chords)
  # behind the wing instead of never (baseline 50 spans). Checked against the uncut 1.5-s Table 3 run
  # (mean CL, CD, tip deflection, frequency over t* 40-66.7); SPHERE_FACTOR=50 restores the old setting.
  python ../common/run_study.py --set conv_dt --set conv_nspan --set conv_pps \
    --set conv_solid_mesh --resume --keep-going \
    --override fluid.nsteps_save="${NSTEPS_SAVE:-500}" --override fluid.sphere_factor="${SPHERE_FACTOR:-2.5}" "$@" \
    || echo "[parameter_sweeps] some cases failed; see results/<set>/<case>/run.log" >&2
  python analysis/sensitivity_analysis.py
  exit 0
fi
if [ "${1:-}" = "paper_legacy" ]; then
  shift
  python ../common/run_study.py --set paper_dt --set paper_nspan --set paper_pps --resume "$@"
  exit 0
fi

if [ "${1:-}" = "--analyse-only" ] || [ "${1:-}" = "--analyze-only" ]; then
  shift
  exec python analysis/sensitivity_analysis.py "$@"
fi

python ../common/run_study.py "$@"

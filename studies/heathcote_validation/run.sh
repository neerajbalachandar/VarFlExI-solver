#!/usr/bin/env bash
# Heathcote et al. (2008) heaving-plate validation (paper Sec. 5) through the production solver.
#   ./run.sh --list                        sets and cases
#   ./run.sh --set smoke                   pipeline check (minutes)
#   ./run.sh --set fig3_kg182 --resume     any set of cases.yaml (see README for cost)
#   ./run.sh --analyse-only                figures/ and tables/ from results/ (headless)
#
# Paper targets (all resumable; extra arguments such as --shard I/N --port P go to run_study.py):
#   ./run.sh stability [...]   fluid-stability candidates (set `stability`, 20 cases incl. the inner
#                              Gamma iteration inner5_r1.0 at dt 5e-3 and 2.5e-3)
#   ./run.sh confirm [...]     the fix with the paper 3T ramp for 6T, twice (set `stability_confirm`)
#   ./run.sh paper [...]       paper sets with the fluid fix HC_FIX (below):
#                                fig3_kg182 (Fig. 3, Table 5 at kG 1.82), resolution (GCI band),
#                                ramp (ramp independence), sphere_sensitivity (wake truncation),
#                                fig4_kg_sweep at kG 0.50, 0.90, 1.30 (+ 1.82 from fig3_kg182) for Fig. 4;
#                              HC_FIG4=full runs the whole 10-point sweep instead (~690 h more).
#   ./run.sh all [...]         stability, confirm, analysis, then paper (one process per shard)
#
# HC_FIX selects the fluid fix applied to the paper sets through run_study.py --override
# (the baseline/ files are not edited, the override is recorded in each run_manifest.yaml):
#   HC_FIX=inner5  (default) inner Gamma iteration, 5 Aitken sweeps, relaxation 1.0 (revision plan P0)
#   HC_FIX=none    the baseline as is (relaxation 0.7; blows up at dt 5e-3, README "Known issue")
#   HC_FIX="--override fluid.relaxation=0.5 ..."   any other candidate, verbatim
# Check tables/heathcote_stability_candidates.csv (written by --analyse-only) before trusting the
# paper sets: the chosen candidate must pass in 2/2 repeats.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/../common/env.sh"
cd "$HERE"

fix_args() {
  case "${HC_FIX:-inner5}" in
    inner5) echo "--override fluid.inner_gamma_iterations=5 --override fluid.relaxation=1.0" ;;
    none)   echo "" ;;
    *)      echo "$HC_FIX" ;;
  esac
}

check_fix() {
  local csv="$HERE/tables/heathcote_stability_candidates.csv"
  if [ "${HC_FIX:-inner5}" = "inner5" ] && [ -f "$csv" ]; then
    if ! grep -q "inner5_r1.0,.*,True$" "$csv"; then
      echo "[heathcote] WARNING: inner5_r1.0 has not passed in $csv; the paper sets may blow up." >&2
    fi
  elif [ ! -f "$csv" ]; then
    echo "[heathcote] note: no stability results analysed yet (./run.sh stability; ./run.sh --analyse-only)." >&2
  fi
}

# Failed cases do not stop a target (--keep-going); they are listed at the end of each run_study call
# and in the analysis. Stability candidates that blew up are not rerun on restart (--skip-failed).
run_stability() {
  python ../common/run_study.py --set "$1" --resume --skip-failed --keep-going --balance "${@:2}" \
    || echo "[heathcote] $1: some candidates failed (expected for unstable ones; see the analysis)" >&2
}

# One run_study call for all paper sets, so that --balance spreads the long cases (resolution fine
# ~105 h, kG 0.5 ~70 h each) over the shards (longest first); all shards must use the same HC_FIX/HC_FIG4.
run_paper() {
  local fig4=(--only 'fig4_kg_sweep/*_kG0.50' --only 'fig4_kg_sweep/*_kG0.90' --only 'fig4_kg_sweep/*_kG1.30')
  [ "${HC_FIG4:-reduced}" = "full" ] && fig4=(--only 'fig4_kg_sweep/*')
  # shellcheck disable=SC2046
  python ../common/run_study.py --set fig3_kg182 --set resolution --set ramp --set sphere_sensitivity \
    --set fig4_kg_sweep --only 'fig3_kg182/*' --only 'resolution/*' --only 'ramp/*' --only 'sphere_sensitivity/*' \
    "${fig4[@]}" --resume --keep-going --balance $(fix_args) "$@" \
    || echo "[heathcote] some paper cases failed; see the list above and results/<set>/<case>/run.log" >&2
}

case "${1:-}" in
  stability)
    shift
    run_stability stability "$@"
    exit 0 ;;
  confirm)
    shift
    run_stability stability_confirm "$@"
    exit 0 ;;
  paper)
    shift
    check_fix
    run_paper "$@"
    MPLBACKEND=Agg python analysis/heathcote_analysis.py
    exit 0 ;;
  all)
    shift
    run_stability stability "$@"
    run_stability stability_confirm "$@"
    MPLBACKEND=Agg python analysis/heathcote_analysis.py
    check_fix
    run_paper "$@"
    MPLBACKEND=Agg python analysis/heathcote_analysis.py
    exit 0 ;;
  --analyse-only)
    shift
    export MPLBACKEND=Agg
    exec python analysis/heathcote_analysis.py "$@" ;;
esac
exec python ../common/run_study.py "$@"

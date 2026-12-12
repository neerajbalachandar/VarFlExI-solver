#!/usr/bin/env bash
# Heathcote et al. (2008) heaving-plate validation (paper Sec. 5) through the production solver.
#   ./run.sh --list                        sets and cases
#   ./run.sh --set smoke                   pipeline check (minutes)
#   ./run.sh --set fig3_kg182 --resume     any set of cases.yaml (see README for cost)
#   ./run.sh --analyse-only                figures/ and tables/ from results/ (headless)
#
# Paper target (resumable; extra arguments such as --shard I/N --port P go to run_study.py):
#   ./run.sh paper [...]       the 22 paper cases, then the analysis:
#                                fig3_kg182     2 cases: tip history at kG 1.82, flexible + inflexible plate
#                                fig4_kg_sweep 18 cases: kG 0.3-1.9 (step 0.2) for each plate; the kG 1.82
#                                               point of the sweep is taken from fig3_kg182
#                                resolution     2 cases: flexible kG 1.82 with half / double the wing
#                                               stations and plate mesh (error bar; middle level = Fig. 3)
#   ./run.sh all [...]         same as paper
#
# Fluid stability: the baseline uses vpm_relaxation: pedrizzetti (README "Known issue"); with the
# former correctedpedrizzetti every kG 1.82 case blew up. HC_FIX="--override fluid.KEY=VALUE ..." passes
# extra overrides to every paper case (recorded in each run_manifest.yaml); default: none.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/../common/env.sh"
cd "$HERE"

fix_args() { echo "${HC_FIX:-}"; }

# One run_study call for the 22 paper cases, so that --balance spreads the long cases (low kG) over the
# parallel processes (longest first); all processes must use the same HC_FIX.
run_paper() {
  # shellcheck disable=SC2046
  python ../common/run_study.py --set fig3_kg182 --set fig4_kg_sweep --set resolution \
    --resume --keep-going --balance $(fix_args) "$@" \
    || echo "[heathcote] some paper cases failed; see the list above and results/<set>/<case>/run.log" >&2
}

case "${1:-}" in
  paper|all)
    shift
    run_paper "$@"
    MPLBACKEND=Agg python analysis/heathcote_analysis.py
    exit 0 ;;
  --analyse-only)
    shift
    export MPLBACKEND=Agg
    exec python analysis/heathcote_analysis.py "$@" ;;
esac
exec python ../common/run_study.py "$@"

#!/usr/bin/env bash
# Paper figures and tables from the study results (nothing is simulated here).
#
#   ./run.sh                       execute paper_results.ipynb in place (outputs kept in the notebook)
#                                  -> figures/*.pdf|png, tables/*.tex|csv, tables/paper_results_report.md
#   ./run.sh --script              same, as a plain Python script (no notebook outputs)
#   ./run.sh --smoke DIR           pipeline test on the smoke sets, written to DIR (never to this folder)
#
# Items whose input results do not exist yet are skipped and listed in tables/paper_results_report.md.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/../common/env.sh"
cd "$HERE"
export MPLBACKEND=Agg
case "${1:-}" in
  --script) python paper_results.py ;;
  --smoke)  [ $# -ge 2 ] || { echo "usage: $0 --smoke DIR" >&2; exit 2; }
            python paper_results.py --smoke --out "$2" ;;
  # Executed with nbclient under the env's python: the `jupyter` on PATH may belong to another
  # interpreter (then the kernel has no dolfin, and Fig. 1, built from the FEniCS operators, is skipped).
  "")       python - <<'EOF'
import nbformat
from nbclient import NotebookClient
nb = nbformat.read("paper_results.ipynb", as_version=4)
NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
nbformat.write(nb, "paper_results.ipynb")
EOF
            cat tables/paper_results_report.md ;;
  *)        echo "usage: $0 [--script | --smoke DIR]" >&2; exit 2 ;;
esac

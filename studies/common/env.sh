# Source this from a study run.sh:  source "$(dirname "$0")/../common/env.sh"
# Sets the environment every coupled VarFlExI run needs.

VARFLEXI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export VARFLEXI_ROOT
export PYTHONPATH="$VARFLEXI_ROOT:$VARFLEXI_ROOT/studies/common:${PYTHONPATH:-}"

# Julia's bundled OpenSSL must win over the conda one when FLOWUnsteady loads
# (otherwise libcrypto symbol errors). Override VARFLEXI_JULIA_SSL_LIB if your
# artifact hash differs:  ls ~/.julia/artifacts/*/lib/libcrypto.so
_ssl_default="$HOME/.julia/artifacts/7f39a18d94f87b5135df6731a327b61b8c463af6/lib"
_ssl_lib="${VARFLEXI_JULIA_SSL_LIB:-$_ssl_default}"
if [ -d "$_ssl_lib" ]; then
  export LD_LIBRARY_PATH="$_ssl_lib:${LD_LIBRARY_PATH:-}"
fi

# Reproducible timings / no oversubscription (time-complexity study overrides these).
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export JULIA_NUM_THREADS="${JULIA_NUM_THREADS:-1}"

# Python with FEniCS 2019 (dolfin) and PyYAML.
if command -v conda >/dev/null 2>&1; then
  set +u
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${VARFLEXI_CONDA_ENV:-fenics-env}"
  set -u 2>/dev/null || true
fi

#!/usr/bin/env python3
"""Heathcote et al. (2008) reduced-frequency sweep with the VALIDATION drivers.

The old version called run_case(fluid_updates={"reduced_frequency": kG}), a
config key that no solver reads; the production fluid has no heave at all, so
every "kG" case was the same static-AoA run (AUDIT F16). The heave validation
lives in three separate programs, which all read the case from environment
variables:

    coupling.py                                          (socket relay)
    solid/elastodynamics_reisner_span_for_validation.py  (plate + root heave BC)
    fluid/fluid_validation_span_heave_viscous.jl         (rVPM/VLM)

    VALIDATION_KG       reduced frequency kG = pi f c / U (f = kG U / (pi c))
    VALIDATION_PLATE    flexible | inflexible | highly_flexible | legacy_tuned | ...
    VALIDATION_OUT_DIR  case directory (solid/, fluid/, coupling/, metadata.json)
    COUPLING_TTOT, COUPLING_NSTEPS, COUPLING_PORT

This script launches the three processes per (plate, kG) case and waits.

kG values: the notebook sweep (notebooks/validation_plots.ipynb KG_VALUES,
0.3-1.9 in steps of 0.2, spanning Heathcote Fig. 5) plus the Fig. 4 point 1.82.

Run length: VALIDATION_TRAMP_PERIODS ramp periods (default 3) + --fit-periods
steady periods (default 8, the notebook fits the last 5), at fixed dt.

Examples
    python scripts/validation/kG.py --dry-run
    python scripts/validation/kG.py --plates flexible --kg 1.82
    LD_LIBRARY_PATH=$HOME/.julia/artifacts/<openssl>/lib \\
        python scripts/validation/kG.py --plates flexible inflexible
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
KG_VALUES = [0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.82, 1.9]
PLATES = ["flexible", "inflexible"]
U_INF, CHORD = 0.30, 0.10


def default_solid_python() -> str:
    conda = shutil.which("conda")
    if conda:
        try:
            base = subprocess.check_output([conda, "info", "--base"], text=True).strip()
            cand = Path(base) / "envs" / "fenics-env" / "bin" / "python"
            if cand.exists():
                return str(cand)
        except Exception:
            pass
    return sys.executable


def case_env(plate: str, kG: float, args) -> tuple[dict, Path]:
    f = kG * U_INF / (math.pi * CHORD)
    tramp_periods = float(os.environ.get("VALIDATION_TRAMP_PERIODS", "3"))
    ttot = (tramp_periods + args.fit_periods) / f
    nsteps = int(math.ceil(ttot / args.dt))
    ttot = nsteps * args.dt
    out = Path(args.results_root) / f"{plate}_kG{round(kG, 2)}"
    env = dict(os.environ)
    env.update({
        "VALIDATION_KG": repr(kG),
        "VALIDATION_PLATE": plate,
        "VALIDATION_OUT_DIR": str(out),
        "VALIDATION_TRAMP_PERIODS": repr(tramp_periods),
        "COUPLING_TTOT": repr(ttot),
        "COUPLING_NSTEPS": str(nsteps),
        "COUPLING_PORT": str(args.port),
        "PYTHONUNBUFFERED": "1",
    })
    return env, out


def run_case(plate: str, kG: float, args) -> int:
    env, out = case_env(plate, kG, args)
    print(f"[{plate} kG={kG}] T={env['COUPLING_TTOT']} s, nsteps={env['COUPLING_NSTEPS']}, "
          f"dt={args.dt}, out={out}")
    if args.dry_run:
        return 0
    if out.exists() and not args.overwrite:
        print(f"  skip: {out} exists (use --overwrite)")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    logs = {k: open(out / f"{k}.log", "w") for k in ("coupling", "solid", "fluid")}
    procs = {}
    try:
        procs["coupling"] = subprocess.Popen([sys.executable, str(REPO / "coupling.py")],
                                             cwd=REPO, env=env, stdout=logs["coupling"],
                                             stderr=subprocess.STDOUT)
        time.sleep(2.0)
        procs["solid"] = subprocess.Popen(
            [args.solid_python, str(REPO / "solid" / "elastodynamics_reisner_span_for_validation.py")],
            cwd=REPO / "solid", env=env, stdout=logs["solid"], stderr=subprocess.STDOUT)
        procs["fluid"] = subprocess.Popen(
            [args.julia, f"--project={args.julia_project}",
             str(REPO / "fluid" / "fluid_validation_span_heave_viscous.jl")],
            cwd=REPO, env=env, stdout=logs["fluid"], stderr=subprocess.STDOUT)
        while True:
            codes = {k: p.poll() for k, p in procs.items()}
            if any(c not in (None, 0) for c in codes.values()):
                bad = {k: c for k, c in codes.items() if c not in (None, 0)}
                print(f"  FAILED: {bad}; see {out}/*.log")
                return 1
            if all(c == 0 for c in codes.values()):
                print("  done")
                return 0
            time.sleep(5.0)
    finally:
        for p in procs.values():
            if p.poll() is None:
                p.terminate()
        for fp in logs.values():
            fp.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plates", nargs="+", default=PLATES)
    ap.add_argument("--kg", nargs="+", type=float, default=KG_VALUES)
    ap.add_argument("--dt", type=float, default=0.005, help="time step [s] (validation default 0.005)")
    ap.add_argument("--fit-periods", type=float, default=8.0,
                    help="forcing periods after the ramp (notebook fits the last 5)")
    ap.add_argument("--results-root", default=str(REPO / "results" / "heathcote_validation"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("COUPLING_PORT", "9000")))
    ap.add_argument("--solid-python", default=default_solid_python())
    ap.add_argument("--julia", default="julia")
    ap.add_argument("--julia-project", default=str(REPO.parent))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    failures = 0
    for plate in args.plates:
        for kG in args.kg:
            failures += run_case(plate, kG, args)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

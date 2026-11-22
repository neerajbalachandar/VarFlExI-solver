"""Free-space rVPM Eulerian field MMS (no wing): spatial and temporal studies.

The manufactured vortex ring (target.MMSTarget) is seeded on a lattice with
Gamma_p = omega*(x_p, 0) h^3 and sigma = lambda h, and advanced by FLOWVPM's
rVPM RK3 with the full-state source of fluid_mms.jl.  Velocity and vorticity
are reconstructed on a fixed Eulerian grid around the final ring position with
FLOWVPM's Biot-Savart / zeta kernels and compared with the exact u*, omega*.

* spatial:  sigma = lambda h refined at fixed lambda and small dt; the Gaussian
  mollification error is O(sigma^2), so the expected order is 2.
* temporal: fixed lattice, dt refined; the smoothing error does not depend on
  dt, so the RK3 order is measured by successive differences of the solutions
  (order 3), alongside the errors against the exact field.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))

from convergence import dump_json, plot_convergence, print_table, verdict, write_table  # noqa: E402
from target import MMSTarget, load_config, write_json  # noqa: E402

JULIA = os.environ.get("JULIA_BIN", "julia")
JULIA_PROJECT = os.environ.get("FLOWUNSTEADY_PROJECT", str(ROOT.parent))


def grid_points(T: MMSTarget, cfg: dict, t_final: float) -> np.ndarray:
    g = cfg["vpm"]["grid"]
    c = T.ring_center(t_final)
    axes = [np.linspace(c[i] - g["half_width"][i], c[i] + g["half_width"][i], g["nodes"][i]) for i in range(3)]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    return np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])


def _run_julia(req: dict, work: Path) -> list:
    work.mkdir(parents=True, exist_ok=True)
    write_json(work / "vpm_request.json", req)
    env = dict(os.environ)
    env.setdefault("JULIA_NUM_THREADS", "8")
    with open(work / "vpm_julia.log", "w") as log:
        rc = subprocess.run([JULIA, f"--project={JULIA_PROJECT}", str(HERE / "study_vpm.jl"),
                             str(work / "vpm_request.json"), str(work / "vpm_result.json")],
                            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        raise RuntimeError(f"study_vpm.jl failed (exit {rc}); see {work / 'vpm_julia.log'}")
    return json.loads((work / "vpm_result.json").read_text())["results"]


def _errors(T, grid, res, t):
    uw, _, om, _, _ = T.ring_fields(grid, t)
    u = np.asarray(res["u"]); w = np.asarray(res["omega"])
    return {"e_u": float(np.linalg.norm(u - uw) / np.linalg.norm(uw)),
            "e_omega": float(np.linalg.norm(w - om) / np.linalg.norm(om)),
            "e_u_max": float(np.max(np.linalg.norm(u - uw, axis=1)) / np.max(np.linalg.norm(uw, axis=1))),
            "e_omega_max": float(np.max(np.linalg.norm(w - om, axis=1)) / np.max(np.linalg.norm(om, axis=1)))}


def run(cfg: dict, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    T = MMSTarget.from_config(cfg)
    man = T.manifest()
    man["include_wing"] = False
    v = cfg["vpm"]
    tf = float(v["final_time"])
    grid = grid_points(T, cfg, tf)
    cases = []
    sp = v["spatial"]
    for h in sp["h"]:
        n = int(round(tf / float(sp["dt"])))
        cases.append({"label": f"spatial_h{h}", "h": h, "lambda": sp["lambda"], "dt": sp["dt"], "nsteps": n, "grid": grid})
    tp = v["temporal"]
    for dt in tp["dts"]:
        n = int(round(tf / float(dt)))
        cases.append({"label": f"temporal_dt{dt}", "h": tp["h"], "lambda": sp["lambda"], "dt": dt, "nsteps": n, "grid": grid})
    results = {r["label"]: r for r in _run_julia({"target": man, "cases": cases}, out)}
    summary = {"final_time": tf, "grid_nodes": len(grid)}
    # spatial
    rows = []
    for h in sp["h"]:
        r = results[f"spatial_h{h}"]
        rows.append({"h": h, "sigma": sp["lambda"] * h, "particles": r["particles"], "wall_s": r["wall_s"],
                     **_errors(T, grid, r, r["time"])})
    sig = [r["sigma"] for r in rows]
    cols = {k: [r[k] for r in rows] for k in ("e_u", "e_omega", "e_u_max", "e_omega_max")}
    ver = {k: verdict(sig, cols[k], sp["expected_order"]) for k in ("e_u", "e_omega")}
    write_table(out / "vpm_spatial.csv", "sigma", sig, cols,
                extra={"h": [r["h"] for r in rows], "particles": [r["particles"] for r in rows]})
    plot_convergence(out / "vpm_spatial", sig, cols, sp["expected_order"], "sigma = lambda h [m]",
                     f"Free-space rVPM field MMS: Eulerian-grid errors vs sigma (lambda={sp['lambda']})")
    print_table("VPM spatial (Eulerian grid)", "sigma", sig, cols, ver)
    summary["spatial"] = {"rows": rows, "verdicts": ver}
    # temporal
    dts = [float(d) for d in tp["dts"]]
    rs = [results[f"temporal_dt{d}"] for d in tp["dts"]]
    ex = [_errors(T, grid, r, r["time"]) for r in rs]
    om_ref = np.linalg.norm(T.ring_fields(grid, tf)[2])
    u_ref = np.linalg.norm(T.ring_fields(grid, tf)[0])
    diff_w = [float(np.linalg.norm(np.asarray(rs[k]["omega"]) - np.asarray(rs[k + 1]["omega"])) / om_ref) for k in range(len(rs) - 1)]
    diff_u = [float(np.linalg.norm(np.asarray(rs[k]["u"]) - np.asarray(rs[k + 1]["u"])) / u_ref) for k in range(len(rs) - 1)]
    dcol = {"self_diff_u": diff_u, "self_diff_omega": diff_w}
    tver = {k: verdict(dts[:-1], dcol[k], tp["expected_order"]) for k in dcol}
    write_table(out / "vpm_temporal_selfconvergence.csv", "dt", dts[:-1], dcol)
    write_table(out / "vpm_temporal_vs_exact.csv", "dt", dts, {k: [e[k] for e in ex] for k in ("e_u", "e_omega")})
    plot_convergence(out / "vpm_temporal", dts[:-1], dcol, tp["expected_order"], "dt [s]",
                     f"Free-space rVPM: successive-dt differences (h={tp['h']}, RK3)")
    print_table("VPM temporal self-convergence", "dt", dts[:-1], dcol, tver)
    summary["temporal"] = {"dts": dts, "vs_exact": ex, "self_differences": dcol, "verdicts": tver}
    dump_json(out / "vpm_summary.json", summary)
    return summary


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "mms_config.yaml"))
    ap.add_argument("--out", default=str(HERE / "results" / "vpm"))
    a = ap.parse_args()
    run(load_config(a.config), Path(a.out))

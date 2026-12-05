"""Entry point for the VarFlExI method-of-manufactured-solutions verification.

    python verification/mms_2/run_mms.py selftest
    python verification/mms_2/run_mms.py structural
    python verification/mms_2/run_mms.py transfer
    python verification/mms_2/run_mms.py vpm
    python verification/mms_2/run_mms.py coupled [--levels 1,2,4] [--variants two_way,prescribed_structure]
    python verification/mms_2/run_mms.py report
    python verification/mms_2/run_mms.py all
    python verification/mms_2/run_mms.py structural --parts scalar --config studies/mms/mms_config.yaml

`--config` selects the MMS config (default: verification/mms_2/mms_config.yaml).
Its `config_dir` names the production configs that supply geometry and material
(config/ here, studies/common/baseline for studies/mms) and its `output_dir`
the results root.  Results go to <output_dir>/<study>/ (CSV tables with observed
orders, PNG/PDF plots, JSON summaries); `report` writes results/MMS_REPORT.md.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))

from target import MMSTarget, config_dir_of, load_config, write_json  # noqa: E402


# ------------------------------------------------------------------ selftest
def selftest(cfg, out: Path) -> dict:
    from scipy.integrate import quad
    out.mkdir(parents=True, exist_ok=True)
    T = MMSTarget.from_config(cfg)
    rng = np.random.default_rng(7)
    t = 0.0137
    X = T.ring_center(t) + rng.uniform(-0.13, 0.13, (200, 3))
    u, J, om, gw, dtw = T.ring_fields(X, t)
    h = 1e-6
    Jfd = np.zeros_like(J); gfd = np.zeros_like(gw)
    for j in range(3):
        e = np.zeros(3); e[j] = h
        up, um = T.ring_fields(X + e, t), T.ring_fields(X - e, t)
        Jfd[:, :, j] = (up[0] - um[0]) / (2 * h); gfd[:, :, j] = (up[2] - um[2]) / (2 * h)
    curl = np.stack([J[:, 2, 1] - J[:, 1, 2], J[:, 0, 2] - J[:, 2, 0], J[:, 1, 0] - J[:, 0, 1]], 1)
    dtfd = (T.ring_fields(X, t + 1e-7)[2] - T.ring_fields(X, t - 1e-7)[2]) / 2e-7
    Xs = X[:40]
    ub, Jb = T.wing_static_field(Xs, t)
    Jbfd = np.zeros_like(Jb)
    for j in range(3):
        e = np.zeros(3); e[j] = 1e-6
        Jbfd[:, :, j] = (T.wing_static_field(Xs + e, t)[0] - T.wing_static_field(Xs - e, t)[0]) / 2e-6
    # _pv_legs and the QUADPACK reference integrate over physical spanwise
    # coordinates [0, T.span], while these representative locations are
    # specified as fractions of the span.
    y0 = T.span * np.array([0.03, 0.3, 0.71, 0.93])
    P = T.cp_point(y0, t)
    pv = T._pv_legs(P, y0, t)

    def comp(k, i):
        def f(eta):
            A = T.bv_point(np.array([eta]), t); B = A + T.leg_vector(np.array([eta]), t)
            return -T.gamma(np.array([eta]), t, ky=1)[0] * T.segment_kernel(P[k][None, :], A, B)[0][i] * (eta - y0[k])
        return quad(f, 0, T.span, weight="cauchy", wvar=y0[k], epsabs=1e-13, epsrel=1e-12, limit=400)[0]
    ref = np.array([[comp(k, i) for i in range(3)] for k in range(4)])
    checks = {
        "ring_jacobian_fd": float(np.abs(J - Jfd).max() / np.abs(J).max()),
        "ring_grad_omega_fd": float(np.abs(gw - gfd).max() / np.abs(gw).max()),
        "ring_divergence": float(np.abs(np.trace(J, axis1=1, axis2=2)).max() / np.abs(J).max()),
        "ring_curl_equals_omega": float(np.abs(curl - om).max() / np.abs(om).max()),
        "ring_dt_omega_fd": float(np.abs(dtfd - dtw).max() / np.abs(dtw).max()),
        "wing_static_jacobian_fd": float(np.abs(Jb - Jbfd).max() / np.abs(Jb).max()),
        "pv_leg_integral_vs_qawc": float(np.abs(pv - ref).max() / np.abs(ref).max()),
    }
    tol = {"ring_jacobian_fd": 1e-7, "ring_grad_omega_fd": 1e-7, "ring_divergence": 1e-12,
           "ring_curl_equals_omega": 1e-12, "ring_dt_omega_fd": 1e-6, "wing_static_jacobian_fd": 1e-7,
           "pv_leg_integral_vs_qawc": 1e-8}
    # Julia vs Python consistency of the fluid hooks
    write_json(out / "selftest_manifest.json", {"target": T.manifest()})
    write_json(out / "selftest_request.json", {"t": t, "points": X[:40]})
    julia = os.environ.get("JULIA_BIN", "julia")
    proj = os.environ.get("FLOWUNSTEADY_PROJECT", str(ROOT.parent))
    code = (f'include("{HERE / "fluid_mms.jl"}"); '
            f'FluidMMS2.selftest("{out / "selftest_manifest.json"}","{out / "selftest_request.json"}","{out / "selftest_julia.json"}")')
    rc = subprocess.run([julia, f"--project={proj}", "-e", code], cwd=ROOT).returncode
    if rc == 0:
        jl = json.loads((out / "selftest_julia.json").read_text())["rows"]
        st = T.vpm_state(X[:40], t)
        for k, kj in (("u", "u"), ("omega", "omega"), ("s_omega", "s")):
            a = np.array([r[kj] for r in jl]); b = st[k]
            checks[f"julia_python_{k}"] = float(np.abs(a - b).max() / np.abs(b).max())
            tol[f"julia_python_{k}"] = 1e-12
        a = np.array([r["J"] for r in jl])
        checks["julia_python_J"] = float(np.abs(a - st["J"]).max() / np.abs(st["J"]).max()); tol["julia_python_J"] = 1e-12
    else:
        checks["julia_python"] = float("nan"); tol["julia_python"] = 0.0
    result = {k: {"value": v, "tolerance": tol[k], "status": "PASS" if (math.isfinite(v) and v <= tol[k]) else "FAIL"}
              for k, v in checks.items()}
    for k, v in result.items():
        print(f"  {v['status']:4s} {k:32s} {v['value']:.3e} (tol {v['tolerance']:.0e})")
    from convergence import dump_json
    dump_json(out / "selftest.json", result)
    return result


# -------------------------------------------------------------------- report
def _fmt(x):
    return "" if x is None or (isinstance(x, float) and not math.isfinite(x)) else (f"{x:.3g}" if isinstance(x, float) else str(x))


def _orders_table(lines, title, verdicts):
    lines.append(f"\n**{title}**\n")
    lines.append("| quantity | expected | pairwise observed orders | least-squares | verdict |")
    lines.append("|---|---|---|---|---|")
    for k, v in verdicts.items():
        pw = ", ".join(_fmt(p) for p in v.get("pairwise", []))
        lines.append(f"| {k} | {v['expected_order']:g} | {pw} | {_fmt(v.get('least_squares'))} | {v['status']} |")


def _visibility_lines(lines, vis) -> None:
    vis = [v for v in vis if v]
    if not vis:
        return
    lines += ["", "Term visibility of the finite-rotation source (|s - s_small| / |s| per block; rotary and "
              "director-specific inertia share of the rotation block):", "",
              "| t | u | w | theta | rotary inertia | director-specific inertia |", "|---|---|---|---|---|---|"]
    for v in vis:
        lines.append(f"| {v['time']:.3g} | {v['finite_vs_small_u']:.2e} | {v['finite_vs_small_w']:.2e} | "
                     f"{v['finite_vs_small_theta']:.2e} | {v.get('rotary_inertia_theta', float('nan')):.2e} | "
                     f"{v.get('director_inertia_theta', float('nan')):.2e} |")


def report(cfg, results: Path) -> Path:
    lines = ["# VarFlExI MMS report", "",
             "Generated by `verification/mms_2/run_mms.py report` from the JSON summaries in this directory.",
             "Methodology, expected orders and deviations from production are documented in "
             "`verification/mms_2/README.md`."]
    p = results / "selftest" / "selftest.json"
    if p.exists():
        d = json.loads(p.read_text())
        lines += ["", "## Self-tests (manufactured solution and Julia/Python consistency)", "",
                  "| check | value | tolerance | status |", "|---|---|---|---|"]
        lines += [f"| {k} | {v['value']:.2e} | {v['tolerance']:.0e} | {v['status']} |" for k, v in d.items()]
    p = results / "structural" / "structural_summary.json"
    if p.exists():
        d = json.loads(p.read_text())
        lines += ["", "## Structural solver (standalone)"]
        if "scalar" in d:
            for k, v in d["scalar"].items():
                _orders_table(lines, f"Scalar generalized-alpha, {k} pair (alpha_m={v['alpha_m']:.4g}, "
                              f"alpha_f={v['alpha_f']:.4g}, gamma={v['gamma']:.4g}, beta={v['beta']:.4g})",
                              {"relative error": v["verdict"]})
        if "spatial" in d:
            _orders_table(lines, "Spatial (static nonlinear, P2 mixed plate); scale h = span/ny", d["spatial"]["verdicts"])
        if "temporal" in d:
            for k, v in d["temporal"].items():
                _orders_table(lines, f"Temporal ({k}: alpha_m={v['alpha_m']:.4g}, alpha_f={v['alpha_f']:.4g})", v["verdicts"])
        if "spatial_finite" in d:
            v = d["spatial_finite"]
            rot = max((r.get("max_rotation_rad", 0.0) for r in v["rows"]), default=0.0)
            _orders_table(lines, f"Spatial, rotation_model finite (geometrically exact director plate; target "
                          f"{v['target'].get('shape')}, rotations up to {rot:.2f} rad)", v["verdicts"])
            _visibility_lines(lines, [v.get("term_visibility")])
        if "temporal_finite" in d:
            for k, v in d["temporal_finite"].items():
                _orders_table(lines, f"Temporal, rotation_model finite ({k}; omega={v['target'].get('omega')} rad/s, "
                              f"solid overrides {v.get('solid_overrides')}): errors against q* (contain the fixed-mesh "
                              f"spatial error)", v["verdicts"])
                if "self_convergence" in v:
                    _orders_table(lines, "Temporal, rotation_model finite: successive-dt differences (time order alone)",
                                  v["self_convergence"]["verdicts"])
                _visibility_lines(lines, v.get("term_visibility") or [])
    p = results / "transfer" / "transfer_summary.json"
    if p.exists():
        d = json.loads(p.read_text())
        lines += ["", "## Interface transfer operators (standalone)"]
        for k, v in d["force"].items():
            _orders_table(lines, f"Force transfer {k} (continuum target: {v['load_model']})", v["verdicts"])
        for k, v in d["displacement"].items():
            note = (f"production map matches interface DOFs by coordinate; the *_legacy_dofmap rows are a "
                    f"diagnostic of the pre-F9 node-id map, which mismatched "
                    f"{[r['dofmap_mismatches'] for r in v['rows']]} interface nodes per level"
                    if k == "crm" else "fixed rbf_radius; the nodal DOF map is not used")
            _orders_table(lines, f"Displacement transfer {k} ({note})", v["verdicts"])
    p = results / "vpm" / "vpm_summary.json"
    if p.exists():
        d = json.loads(p.read_text())
        lines += ["", "## Fluid rVPM field (standalone, free space, Eulerian grid)"]
        _orders_table(lines, "Spatial (sigma ~ h^0.75; order measured against h)", d["spatial"]["verdicts"])
        _orders_table(lines, "Temporal (successive-dt differences, RK3)", d["temporal"]["verdicts"])
    p = results / "coupled" / "coupled_summary.json"
    if p.exists():
        d = json.loads(p.read_text())
        lines += ["", "## Coupled fluid-structure solver", "",
                  "Errors are evaluated at the common time t_c = t_f - dt_0 (a fluid callback at every level); "
                  "`max_t` rows use max_t ||e(t)|| / max_t ||exact(t)||. Expected order 1: explicit staggering "
                  "and the backward-difference kinematic surface velocity u_kin = -(X^(n+1) - X^n)/dt are first order in dt "
                  "(the load is extrapolated to the generalized-alpha stage, the geometry is interpolated to the "
                  "VLM nodes, and VLM Gamma relaxation is off). `t0_*` rows (t = 0, no time step, zero surface "
                  "velocity) isolate the lifting-line spatial operator, expected order 2. On the dynamic levels, "
                  "circulation, force, and edge geometry can converge faster than order 1 while spatial and particle "
                  "errors dominate; the plate response to the lagged load is where the first-order staggering error "
                  "is most visible.", "",
                  "Variants: `two_way` is the full problem; `prescribed_structure` imposes q*(t) exactly and "
                  "isolates fluid + transfer errors; `bc_without_surface_velocity` is a NEGATIVE CONTROL: its "
                  "manufactured BC omits the kinematic surface velocity u_kin (the pre-F2 production behaviour) while "
                  "the fluid now includes u_kin, so its circulation and force errors are expected to plateau near 1%. "
                  "A PLATEAU/FAIL verdict for that variant confirms that the fluid sees the plate velocity. "
                  "`two_way_finite` is `two_way` with the geometrically exact plate (solid rotation_model finite) "
                  "on the finite-twist target (rigid chord-section rotation of order 0.6 rad)."]
        for var, v in d.items():
            if "verdicts" not in v:
                lines.append(f"\n{var}: {v.get('status')} {v.get('levels')}")
                continue
            lv = ", ".join(f"r={e['r']} ({e['status']}, {e.get('wall_s', 0):.0f}s)" for e in v["levels"])
            lines.append(f"\nLevels: {lv}")
            _orders_table(lines, f"{var}: errors at t_c = t_f - dt_0 and max over time, vs 1/r", v["verdicts"])
            vf = results / "coupled" / var / "term_visibility.json"
            if vf.exists():
                _visibility_lines(lines, json.loads(vf.read_text()))
    out = results / "MMS_REPORT.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("selftest", "structural", "transfer", "vpm", "coupled", "report", "all"))
    ap.add_argument("--config", default=str(HERE / "mms_config.yaml"))
    ap.add_argument("--results", default=None)
    ap.add_argument("--levels", default=None, help="coupled refinement factors, e.g. 1,2,4,8")
    ap.add_argument("--variants", default=None, help="two_way,prescribed_structure")
    ap.add_argument("--parts", default="scalar,spatial,temporal",
                    help="structural parts: scalar,spatial,temporal,spatial_finite,temporal_finite")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    results = Path(a.results) if a.results else (ROOT / cfg.get("output_dir", "verification/mms_2/results"))
    print(f"MMS config: {Path(a.config).resolve()}\nproduction configs (geometry/material): {config_dir_of(cfg)}\n"
          f"results: {results}")
    modes = ["selftest", "structural", "transfer", "vpm", "coupled", "report"] if a.mode == "all" else [a.mode]
    for m in modes:
        print(f"\n######## {m}")
        if m == "selftest":
            selftest(cfg, results / "selftest")
        elif m == "structural":
            import study_structural
            study_structural.run(cfg, results / "structural", tuple(a.parts.split(",")))
        elif m == "transfer":
            import study_transfer
            study_transfer.run(cfg, results / "transfer")
        elif m == "vpm":
            import study_vpm
            study_vpm.run(cfg, results / "vpm")
        elif m == "coupled":
            import coupled
            levels = [int(x) for x in a.levels.split(",")] if a.levels else None
            variants = a.variants.split(",") if a.variants else None
            coupled.run_study(cfg, results / "coupled", variants=variants, levels=levels)
        elif m == "report":
            report(cfg, results)


if __name__ == "__main__":
    main()

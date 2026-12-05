"""Standalone structural MMS: scalar generalized-alpha check, spatial and temporal plate studies.

The plate studies use the production ReissnerMindlinModel (forms, P2 mixed
element, clamped root, generalized-alpha residual and update) with the
independent manufactured source of solid_source.PlateMMS.

* spatial: static nonlinear MMS, internal_work(q_h) = s(q*), no time error;
* temporal: dynamic MMS with a target that the P2 space represents exactly,
  so the measured error is the time-integration error alone;
* scalar: y'' + w^2 y = f with the production coefficient/update functions.
* spatial_finite / temporal_finite: the same studies for rotation_model finite
  (geometrically exact director plate) on the finite-twist target with
  rotations of order 1 rad (config structural.finite).  The finite target is
  not P2-exact, so the temporal study also reports successive-dt differences
  on its fixed mesh (the spatial error cancels in them); the term-visibility
  ratios (solid_source.PlateMMS.term_visibility) show how much of the source
  only the finite-rotation terms produce.
Each plate study is run with the verification alpha pair; the temporal and
scalar studies are repeated with the production pair from solid_params.yaml.
"""

from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "solid"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from convergence import dump_json, observed_orders, plot_convergence, print_table, verdict, write_table  # noqa: E402
from target import MMSTarget, config_dir_of, load_config  # noqa: E402


def _solid_cfg(cfg):
    return yaml.safe_load((config_dir_of(cfg) / "solid_params.yaml").read_text())


def scalar_check(cfg, alpha_m, alpha_f):
    from utils.generalized_alpha_coefficients import acceleration, parameters, velocity
    sc = cfg["structural"]["scalar_check"]
    w = float(sc["omega"]); Tf = float(sc["final_time"])
    gamma, beta = parameters(alpha_m, alpha_f)
    y_ex = lambda t: math.sin(w * t) + 0.5 * t * t
    v_ex = lambda t: w * math.cos(w * t) + t
    a_ex = lambda t: -w * w * math.sin(w * t) + 1.0
    f = lambda t: a_ex(t) + w * w * y_ex(t)
    errs = []
    for dt in sc["dts"]:
        n = int(round(Tf / dt))
        y, v, a = y_ex(0.0), v_ex(0.0), a_ex(0.0)
        for k in range(n):
            ts = k * dt + (1.0 - alpha_f) * dt
            # (1-am) a1 + am a + w^2 ((1-af) y1 + af y) = f(ts), a1 = acceleration(y1, ...)
            c0 = acceleration(0.0, y, v, a, dt, beta)          # a1 = c0 + y1/(beta dt^2)
            c1 = 1.0 / (beta * dt * dt)
            lhs = (1 - alpha_m) * c1 + w * w * (1 - alpha_f)
            rhs = f(ts) - alpha_m * a - (1 - alpha_m) * c0 - w * w * alpha_f * y
            y1 = rhs / lhs
            a1 = acceleration(y1, y, v, a, dt, beta)
            v = velocity(a1, v, a, dt, gamma)
            y, a = y1, a1
        errs.append(abs(y - y_ex(n * dt)) / max(abs(y_ex(n * dt)), 1e-300))
    v_ = verdict(sc["dts"], errs, 2.0)
    return {"alpha_m": alpha_m, "alpha_f": alpha_f, "gamma": gamma, "beta": beta,
            "dts": sc["dts"], "errors": errs, **{"verdict": v_}}


def _finite_cfg(cfg, part):
    """(cfg with the finite target, solid overrides) of structural.finite.<part>."""
    fin = cfg["structural"]["finite"]
    c2 = copy.deepcopy(cfg)
    c2["target"]["structure"].update(fin.get("structure", {}))
    c2["target"]["structure"].update(fin[part].get("structure", {}))
    solid_over = {**fin.get("solid", {}), **fin[part].get("solid", {})}
    return c2, solid_over


def _model(cfg, nx, ny, dt, alpha_m, alpha_f, quad=None, solid_over=None):
    from dolfin import Constant
    from utils import ReissnerMindlinModel, SolidDomain
    s = {**_solid_cfg(cfg), **(solid_over or {})}
    dom = SolidDomain(span=s["span"], root_chord=s["root_chord"], tip_chord=s["tip_chord"],
                      thickness_ratio=s["thickness_ratio"], leading_edge_sweep=s.get("leading_edge_sweep", 0.0),
                      nx=nx, ny=ny, n_span_comm=max(1, ny // 2), span_sampling_mode="midpoint")
    model = ReissnerMindlinModel(domain=dom, E=s["E"], nu=s["nu"], rho_s=s["rho_s"], eta_m=s["eta_m"],
                                 eta_k=s["eta_k"], kappa_shear=s["kappa_shear"], dt=Constant(dt),
                                 alpha_m=alpha_m, alpha_f=alpha_f,
                                 geometric_nonlinearity=s.get("geometric_nonlinearity", True),
                                 include_quadratic_inplane_strain=s.get("include_quadratic_inplane_strain", True),
                                 quadrature_degree=quad,
                                 rotation_model=s.get("rotation_model", "small"),
                                 rotary_inertia=s.get("rotary_inertia"))
    return model, s


def _newton(F_assemble, J_assemble, q, bcs0, newton, label="", ref_norm=1.0):
    from dolfin import Function
    dq = Function(q.function_space())
    r0 = None
    for it in range(int(newton["maxiter"])):
        b = F_assemble()
        for bc in bcs0:
            bc.apply(b)
        rn = b.norm("l2")
        r0 = rn if r0 is None else r0
        if rn <= float(newton["atol"]) * max(ref_norm, 1.0) or rn <= float(newton["rtol"]) * max(ref_norm, 1e-300):
            return it, rn
        A = J_assemble()
        for bc in bcs0:
            bc.apply(A)
        from dolfin import solve
        solve(A, dq.vector(), b, "mumps")
        q.vector().axpy(-1.0, dq.vector())
    raise RuntimeError(f"Newton did not converge {label}: |r|={rn:.3e}")


def _homogeneous(bcs):
    from dolfin import DirichletBC
    out = []
    for bc in bcs:
        h = DirichletBC(bc)
        h.homogenize()
        out.append(h)
    return out


def spatial_study(cfg, out: Path, alpha_m, alpha_f, finite=False):
    from dolfin import TestFunction, TrialFunction, assemble, derivative, split
    from solid_source import PlateMMS
    if finite:
        cfg_spatial, solid_over = _finite_cfg(cfg, "spatial")
        st = cfg["structural"]["finite"]["spatial"]
        sfx, title = "_finite", "static, rotation_model finite"
    else:
        st = cfg["structural"]["spatial"]
        cfg_spatial, solid_over = copy.deepcopy(cfg), None
        cfg_spatial["target"]["structure"]["shape"] = st.get("target_shape", "twist")
        sfx, title = "", "static nonlinear"
    T = MMSTarget.from_config(cfg_spatial)
    rows = []
    visibility = None
    for nx, ny in st["meshes"]:
        t0 = time.time()
        model, s = _model(cfg, nx, ny, 1e-3, alpha_m, alpha_f, quad=cfg["structural"]["quadrature_degree"],
                          solid_over=solid_over)
        mms = PlateMMS(T, model, s, cfg["structural"]["quadrature_degree"], load_mode=None)
        if finite and visibility is None:
            visibility = mms.term_visibility(st["load_time"])
        dqt = TestFunction(model.V)
        src = assemble(mms.static_source(st["load_time"], split(dqt)))
        res = model.internal_work(model.q, model.q_test)
        jac = derivative(res, model.q, model.dq_trial)
        model.q.assign(mms.project_exact(st["load_time"]))  # initial guess near the solution
        bcs0 = _homogeneous(model.bcs)
        for bc in model.bcs:
            bc.apply(model.q.vector())
        it, rn = _newton(lambda: assemble(res) - src, lambda: assemble(jac), model.q, bcs0,
                         cfg["structural"]["newton"], f"static {nx}x{ny}", ref_norm=src.norm("l2"))
        e = mms.errors(model.q, st["load_time"])
        interp = mms.errors(mms.project_exact(st["load_time"]), st["load_time"])
        rows.append({"nx": nx, "ny": ny, "h": T.span / ny, "newton_iterations": it, "residual": rn,
                     **e, **{f"projection_{k}": v for k, v in interp.items() if k.startswith("e_")},
                     "wall_s": time.time() - t0})
        if finite:
            rows[-1]["max_rotation_rad"] = _max_rotation(model.q)
        print(f"  static{sfx} {nx}x{ny}: e_w={e['e_w']:.3e} e_thx={e['e_theta_x']:.3e} ({time.time()-t0:.1f}s)")
    h = [r["h"] for r in rows]
    cols = {k: [r[k] for r in rows] for k in ("e_u", "e_w", "e_theta_x", "e_theta_y")}
    cols_h1 = {k: [r[k] for r in rows] for k in ("e_w_h1", "e_theta_h1")}
    ver = {k: verdict(h, v, st["expected_order_l2"]) for k, v in cols.items()}
    ver.update({k: verdict(h, v, st["expected_order_h1"]) for k, v in cols_h1.items()})
    projection_cols = {key: [r[key] for r in rows] for key in
                       ("projection_e_u", "projection_e_theta_y", "projection_e_w_h1")}
    extra = {"nx": [r["nx"] for r in rows], "ny": [r["ny"] for r in rows]}
    if finite:
        extra["max_rotation_rad"] = [f"{r['max_rotation_rad']:.4f}" for r in rows]
    write_table(out / f"structural_spatial{sfx}.csv", "h_span", h,
                {**cols, **cols_h1, **projection_cols, "abs_v": [r["abs_v"] for r in rows]}, extra=extra)
    plot_convergence(out / f"structural_spatial{sfx}", h, {**cols, **cols_h1},
                     {"L2": st["expected_order_l2"], "H1": st["expected_order_h1"]},
                     "h = span/ny (h_chord = h/4, fixed aspect)",
                     f"Structural spatial MMS ({title}, P2 mixed RM plate)")
    print_table(f"structural spatial ({title})", "h", h, {**cols, **cols_h1}, ver)
    res = {"rows": rows, "verdicts": ver, "target": dict(T.structure)}
    if finite:
        res["term_visibility"] = visibility
        res["solid_overrides"] = solid_over
        print(f"  term visibility (finite): {visibility}")
    return res


def _max_rotation(q):
    """max |theta| over the plate DOFs (the director angle of the finite model)."""
    V = q.function_space()
    x = q.vector().get_local()
    tx = x[V.sub(2).sub(0).dofmap().dofs()]
    ty = x[V.sub(2).sub(1).dofmap().dofs()]
    return float(np.max(np.hypot(tx, ty)))


def temporal_study(cfg, out: Path, alpha_m, alpha_f, tag, finite=False):
    from dolfin import Function, TestFunction, assemble, split
    from solid_source import PlateMMS
    if finite:
        cfg_t, solid_over = _finite_cfg(cfg, "temporal")
        st = cfg["structural"]["finite"]["temporal"]
        tag = f"finite_{tag}"
    else:
        st = cfg["structural"]["temporal"]
        cfg_t, solid_over = copy.deepcopy(cfg), None
        cfg_t["target"]["structure"]["shape"] = "p2_bending"
    T = MMSTarget.from_config(cfg_t)
    nx, ny = st["mesh"]
    rows = []
    finals = []
    visibility = []
    for dt in st["dts"]:
        t0 = time.time()
        model, s = _model(cfg_t, nx, ny, dt, alpha_m, alpha_f, quad=cfg["structural"]["quadrature_degree"],
                          solid_over=solid_over)
        mms = PlateMMS(T, model, s, cfg["structural"]["quadrature_degree"], load_mode=None)
        if finite and not visibility:
            n_vis = 4
            visibility = [mms.term_visibility(st["final_time"] * (j + 1) / n_vis) for j in range(n_vis)]
        dqt = split(TestFunction(model.V))
        model.q_old.assign(mms.project_exact(0.0, 0))
        model.v_old.assign(mms.project_exact(0.0, 1))
        model.a_old.assign(mms.project_exact(0.0, 2))
        model.q.assign(model.q_old)
        bcs0 = _homogeneous(model.bcs)
        n = int(round(st["final_time"] / dt))
        failed = None
        for k in range(n):
            ts = k * dt + (1.0 - alpha_f) * dt
            src = assemble(mms.dynamic_source(ts, dqt, with_load=False))
            try:
                _newton(lambda: assemble(model.residual) - src, lambda: assemble(model.jacobian), model.q,
                        bcs0, cfg["structural"]["newton"], f"dt={dt} step {k+1}", ref_norm=src.norm("l2"))
            except RuntimeError as exc:
                failed = f"step {k+1}: {exc}"
                break
            model.update_fields()
            if not np.all(np.isfinite(model.q.vector().get_local())) or model.q.vector().norm("l2") > 1e6:
                failed = f"step {k+1}: state blew up"
                break
        if failed:
            e = {key: float("nan") for key in ("e_u", "e_v", "e_w", "e_theta_x", "e_theta_y")}
            finals.append(None)
        else:
            e = mms.errors(model.q_old, n * dt)
            finals.append((model, mms, model.q_old.vector().get_local().copy()))
        rows.append({"dt": dt, "steps": n, "failed": failed, **e, "wall_s": time.time() - t0})
        if finite:
            rows[-1]["max_rotation_rad"] = _max_rotation(model.q_old) if not failed else float("nan")
        print(f"  [{tag}] dt={dt}: e_w={e['e_w']:.3e} e_u={e['e_u']:.3e} {failed or ''} ({time.time()-t0:.1f}s)")
    dts = [r["dt"] for r in rows]
    comps = ("e_u", "e_w", "e_theta_x", "e_theta_y") if finite else ("e_u", "e_w", "e_theta_y")
    cols = {k: [r[k] for r in rows] for k in comps}
    ver = {k: verdict(dts, v, st["expected_order"]) for k, v in cols.items()}
    extra = {"steps": [r["steps"] for r in rows]}
    if finite:
        extra["max_rotation_rad"] = [f"{r['max_rotation_rad']:.4f}" for r in rows]
    write_table(out / f"structural_temporal_{tag}.csv", "dt", dts, cols, extra=extra)
    plot_convergence(out / f"structural_temporal_{tag}", dts, cols, st["expected_order"], "dt [s]",
                     f"Structural temporal MMS ({tag}: alpha_m={alpha_m:.4g}, alpha_f={alpha_f:.4g})")
    print_table(f"structural temporal ({tag})", "dt", dts, cols, ver)
    res = {"alpha_m": alpha_m, "alpha_f": alpha_f, "rows": rows, "verdicts": ver, "target": dict(T.structure)}
    if finite:
        # Successive-dt differences |q_dt - q_dt/2| / |q*| on the fixed mesh: the spatial error of the
        # (non-P2) finite target cancels, so these measure the time-integration order alone.
        sc = {k: [] for k in ("d_u", "d_w", "d_theta_x", "d_theta_y")}
        sdts = []
        for a, b in zip(finals, finals[1:]):
            if a is None or b is None:
                continue
            model_b, mms_b, xb = b
            diff = Function(model_b.V)
            diff.vector().set_local(a[2] - xb)
            diff.vector().apply("insert")
            ref = mms_b.errors(model_b.q_old, st["final_time"])
            uh, wh, th = split(diff)
            d = lambda f: float(assemble(f * mms_b.dxq))
            sc["d_u"].append(math.sqrt(d(uh[0] ** 2)) / ref["norm_u"])
            sc["d_w"].append(math.sqrt(d(wh ** 2)) / ref["norm_w"])
            sc["d_theta_x"].append(math.sqrt(d(th[0] ** 2)) / ref["norm_theta"])
            sc["d_theta_y"].append(math.sqrt(d(th[1] ** 2)) / ref["norm_theta"])
            sdts.append(dts[finals.index(a)])
        if len(sdts) >= 2:
            sver = {k: verdict(sdts, v, st["expected_order"]) for k, v in sc.items()}
            write_table(out / f"structural_temporal_{tag}_selfconvergence.csv", "dt", sdts, sc)
            print_table(f"structural temporal ({tag}), successive differences", "dt", sdts, sc, sver)
            res["self_convergence"] = {"dts": sdts, **{k: v for k, v in sc.items()}, "verdicts": sver}
        res["term_visibility"] = visibility
        res["solid_overrides"] = solid_over
        print(f"  term visibility (finite, t = T/4 .. T): {visibility}")
    return res


def run(cfg, out: Path, parts=("scalar", "spatial", "temporal")):
    out.mkdir(parents=True, exist_ok=True)
    s = _solid_cfg(cfg)
    # Production generalized-alpha weights from config/solid_params.yaml alpha_inf
    # (Chung-Hulbert, old-state convention; audit F1 fixed the formula).
    sys.path.insert(0, str(ROOT / "solid"))
    from utils.generalized_alpha_coefficients import parameters_from_spectral_radius
    am, af = parameters_from_spectral_radius(float(s.get("alpha_inf", 0.9)))
    # Merge into an existing summary so the parts can be run separately
    # (studies/mms/run.sh scalar | structural) without discarding each other.
    summary_path = out / "structural_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary.update({"production_alpha": [am, af], "alpha_inf": float(s.get("alpha_inf", 0.9)),
                    "config_dir": str(config_dir_of(cfg))})
    if "scalar" in parts:
        summary["scalar"] = {"production": scalar_check(cfg, am, af)}
        for k, v in summary["scalar"].items():
            print_table(f"scalar generalized-alpha ({k})", "dt", v["dts"], {"rel_err": v["errors"]},
                        {"rel_err": v["verdict"]})
            write_table(out / f"scalar_genalpha_{k}.csv", "dt", v["dts"], {"rel_err": v["errors"]})
    if "spatial" in parts:
        summary["spatial"] = spatial_study(cfg, out, am, af)
    if "temporal" in parts:
        summary["temporal"] = {"production": temporal_study(cfg, out, am, af, "production_alpha")}
    if "spatial_finite" in parts:
        summary["spatial_finite"] = spatial_study(cfg, out, am, af, finite=True)
    if "temporal_finite" in parts:
        summary["temporal_finite"] = {"production": temporal_study(cfg, out, am, af, "production_alpha", finite=True)}
    dump_json(summary_path, summary)
    return summary


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "mms_config.yaml"))
    ap.add_argument("--out", default=str(HERE / "results" / "structural"))
    ap.add_argument("--parts", default="scalar,spatial,temporal")
    a = ap.parse_args()
    run(load_config(a.config), Path(a.out), tuple(a.parts.split(",")))

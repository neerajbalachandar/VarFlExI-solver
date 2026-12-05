"""Coupled VarFlExI MMS: case generation, three-process launch, error extraction.

Each refinement level r runs the production coupler, solid and fluid exactly
as run.sh does (sockets, CRM/RBF transfer, explicit staggering) with
  n_span = r n0, nx = r nx0, ny = r ny0, dt = dt0 / r, particle spacing
  h = h0 r^(-p)  (p = particle_refinement_exponent; sigma = lambda h),
and the MMS manifest that activates the source hooks in fluid and solid.

Variants
  two_way               full coupled problem
  prescribed_structure  the solid imposes q*(t) exactly: isolates fluid +
                        transfer errors (one-way)
  bc_without_surface_velocity
                        diagnostic: two-way, but the manufactured BC omits the
                        surface velocity. Before audit F2 this was what the
                        production fluid effectively solved (FLOWUnsteady's
                        Vkin was zero at the control points); after the fix the
                        fluid includes Vkin, so this variant is the inconsistent
                        one and must NOT converge.
  further variants      coupled.variant_overrides.<name> = {base: <one of the above>,
                        solid: {...solid_params overrides}, structure: {...target
                        overrides}}; e.g. two_way_finite = two_way with the
                        geometrically exact plate (rotation_model finite) and the
                        finite-twist target (rotations of order 1 rad).
"""

from __future__ import annotations

import copy
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))

from convergence import dump_json, plot_convergence, print_table, verdict, write_table  # noqa: E402
from target import MMSTarget, config_dir_of, level_tables, load_config, write_json  # noqa: E402

PYTHON = os.environ.get("MMS_PYTHON", sys.executable)
JULIA = os.environ.get("JULIA_BIN", "julia")
JULIA_PROJECT = os.environ.get("FLOWUNSTEADY_PROJECT", str(ROOT.parent))


# --------------------------------------------------------------- configs
def write_flat_yaml(path: Path, data: dict) -> None:
    """Flat key: value YAML with flow lists (the fluid's parser needs this form)."""
    def fmt(v):
        if isinstance(v, bool):
            return "true" if v else "false"
        if v is None:
            return "null"
        if isinstance(v, (list, tuple)):
            return "[" + ", ".join(fmt(x) for x in v) + "]"
        if isinstance(v, float):
            return repr(v)
        if isinstance(v, str):
            return f'"{v}"' if (v == "" or any(c in v for c in ":#[]{},")) else v
        return str(v)
    lines = []
    for k, v in data.items():
        if isinstance(v, dict):
            raise ValueError(f"nested config key {k} is not supported by the fluid parser")
        lines.append(f"{k}: {fmt(v)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def level_parameters(cfg: dict, r: int) -> dict:
    c = cfg["coupled"]
    base = c["base"]
    p = float(c.get("particle_refinement_exponent", 0.5))
    dt = float(base["dt"]) / r
    nsteps = int(round(float(c["final_time"]) / dt))
    if abs(nsteps * dt - float(c["final_time"])) > 1e-12:
        raise ValueError("final_time must be an integer multiple of dt at every level")
    return {"r": r, "n_span": int(base["n_span"]) * r, "nx": int(base["nx"]) * r, "ny": int(base["ny"]) * r,
            "dt": dt, "nsteps": nsteps, "h": float(base["h"]) * r ** (-p), "lambda": float(c["lambda"])}


def eulerian_grid(cfg: dict) -> np.ndarray:
    g = cfg["coupled"]["grid"]
    axes = [np.linspace(lo, hi, n) for (lo, hi), n in zip(g["bounds"], g["nodes"])]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    return np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])


BASE_VARIANTS = ("two_way", "prescribed_structure", "bc_without_surface_velocity")


def variant_spec(cfg: dict, variant: str) -> dict:
    """Base behaviour + solid/target overrides of a coupled variant."""
    if variant in BASE_VARIANTS:
        return {"base": variant, "solid": {}, "structure": {}}
    ov = cfg["coupled"].get("variant_overrides", {}).get(variant)
    if ov is None:
        raise ValueError(f"unknown coupled variant {variant!r} (no coupled.variant_overrides entry)")
    base = str(ov.get("base", "two_way"))
    if base not in BASE_VARIANTS:
        raise ValueError(f"{variant}: base must be one of {BASE_VARIANTS}")
    return {"base": base, "solid": dict(ov.get("solid", {})), "structure": dict(ov.get("structure", {}))}


def variant_config(cfg: dict, variant: str) -> dict:
    spec = variant_spec(cfg, variant)
    if not spec["structure"]:
        return cfg
    cfg = copy.deepcopy(cfg)
    cfg["target"]["structure"].update(spec["structure"])
    return cfg


def prepare_case(cfg: dict, r: int, variant: str, out_root: Path) -> dict:
    spec = variant_spec(cfg, variant)
    cfg = variant_config(cfg, variant)
    lev = level_parameters(cfg, r)
    case = out_root / variant / f"level_{r}"
    if case.exists():
        shutil.rmtree(case)
    (case / "config").mkdir(parents=True)
    prod_dir = config_dir_of(cfg)
    fluid = yaml.safe_load((prod_dir / "fluid_params.yaml").read_text())
    solid = yaml.safe_load((prod_dir / "solid_params.yaml").read_text())
    coupling = yaml.safe_load((prod_dir / "coupling_params.yaml").read_text())
    c = cfg["coupled"]
    T = MMSTarget.from_config(cfg, prod_dir)
    sys.path.insert(0, str(ROOT / "solid"))
    from utils.generalized_alpha_coefficients import parameters_from_spectral_radius
    am, af = parameters_from_spectral_radius(float(solid.get("alpha_inf", 0.9)))  # production pair
    run_name = f"mms_{variant}_L{r}"
    fluid.update({
        "run_name": run_name, "n_span": lev["n_span"], "particles_per_step": 0,
        "start_with_wake": False, "unsteady": False, "shed_boundarylayer": False,
        "viscous_scheme": "none", "vpm_sfs": "none", "section_polar": "", "section_polar_path": "",
        "relaxation": float(c["vlm_relaxation"]), "wake_coupled": True,
        "unsteady_force_model": T.unsteady_force_model,
        "rho": T.rho_air, "vinf": T.vinf, "aoa_deg": T.aoa_deg,
        "sigma_surface": float(cfg["fluid"]["sigma_surface"]),
        "save_directory": str(case / "fluid") + "/", "nsteps_save": lev["nsteps"] + 10,
        "max_particles": 400000, "prompt": False, "save_horseshoes": False,
    })
    solid.update({
        "nx": lev["nx"], "ny": lev["ny"], "alpha_m": am, "alpha_f": af, "force_ramp_iters": 1,
        "newton_atol": float(c.get("newton_atol", 1.0e-10)),
        "newton_rtol": 1.0e-11, "newton_maxiter": 40,
        "results_root": str(case) + "/", "output_dir": str(case / "solid") + "/", "output_run_name": run_name,
    })
    solid.update(spec["solid"])
    crm_moment = bool(c.get("crm_moment_conservative", False))
    coupling.update({
        "total_time": float(c["final_time"]), "n_steps": lev["nsteps"], "comm_nspan": lev["n_span"],
        "port": free_port(), "force_relax": 1.0, "geom_relax": 1.0,
        "force_transfer_mode": c["force_transfer_mode"], "displacement_transfer_mode": c["displacement_transfer_mode"],
        "crm_moment_conservative": crm_moment, "span_sampling_mode": "midpoint",
        "results_root": str(case) + "/",
    })
    for name, data in (("fluid_params.yaml", fluid), ("solid_params.yaml", solid), ("coupling_params.yaml", coupling)):
        write_flat_yaml(case / "config" / name, data)
    load_mode = "uniform_chord" if (c["force_transfer_mode"] == "crm" and not crm_moment) else "line_at_force_point"
    t0 = time.time()
    # Diagnostic variant: manufactured BC without the surface velocity (the
    # pre-F2 production behaviour); with Vkin restored it must plateau.
    tables = level_tables(T, lev["n_span"], lev["dt"], lev["nsteps"], af,
                          include_vkin=(spec["base"] != "bc_without_surface_velocity"))
    grid = eulerian_grid(cfg)
    manifest = {
        "variant": variant, "base_variant": spec["base"], "target": T.manifest(), "level": lev,
        "tables": tables, "grid": {"points": grid},
        "output_every": int(c["output_every"]),
        # Grid snapshots at common physical times t = j*m*dt_0 (callback k = j*m*r + 1).
        "grid_steps": sorted({1 + j * int(c["grid_every_coarse_steps"]) * r
                              for j in range(lev["nsteps"] // (int(c["grid_every_coarse_steps"]) * r) + 1)
                              if 1 + j * int(c["grid_every_coarse_steps"]) * r <= lev["nsteps"]}),
        "solid": {"load_mode": load_mode, "quadrature_degree": int(cfg["structural"]["quadrature_degree"])},
        "paths": {"fluid_history": str(case / "fluid_mms_history.jsonl"), "solid_history_dir": str(case)},
    }
    write_json(case / "mms_manifest.json", manifest)
    print(f"[{variant} L{r}] case prepared in {time.time()-t0:.1f}s: n_span={lev['n_span']} "
          f"mesh={lev['nx']}x{lev['ny']} dt={lev['dt']:.3g} steps={lev['nsteps']} h={lev['h']:.4g}")
    return {"case": case, "level": lev, "manifest": case / "mms_manifest.json"}


# ---------------------------------------------------------------- launch
def run_case(prep: dict, timeout_s: float) -> dict:
    case: Path = prep["case"]
    cfgdir = case / "config"
    env = dict(os.environ, PYTHONPATH=f"{ROOT}:{os.environ.get('PYTHONPATH', '')}")
    env.setdefault("JULIA_NUM_THREADS", "8")
    logs = {k: open(case / f"{k}.log", "w") for k in ("coupler", "solid", "fluid")}
    procs = {}
    t0 = time.time()
    try:
        procs["coupler"] = subprocess.Popen([PYTHON, "coupling/varflexi.py", "--config_path", str(cfgdir)],
                                            cwd=ROOT, env=env, stdout=logs["coupler"], stderr=subprocess.STDOUT)
        time.sleep(2.0)
        procs["solid"] = subprocess.Popen([PYTHON, "solid/structural_solver.py", "--config_path", str(cfgdir),
                                           "--mms-manifest", str(prep["manifest"])],
                                          cwd=ROOT, env=env, stdout=logs["solid"], stderr=subprocess.STDOUT)
        procs["fluid"] = subprocess.Popen([JULIA, f"--project={JULIA_PROJECT}", "fluid/fluid.jl",
                                           "--fluid", str(cfgdir / "fluid_params.yaml"),
                                           "--solid", str(cfgdir / "solid_params.yaml"),
                                           "--coupling", str(cfgdir / "coupling_params.yaml"),
                                           "--mms-manifest", str(prep["manifest"])],
                                          cwd=ROOT, env=env, stdout=logs["fluid"], stderr=subprocess.STDOUT)
        status = "ok"
        while True:
            codes = {k: p.poll() for k, p in procs.items()}
            if all(c is not None for c in codes.values()):
                break
            failed = [k for k, c in codes.items() if c not in (None, 0)]
            if failed:
                status = f"process failed: {failed} (exit {[codes[k] for k in failed]})"
                time.sleep(5.0)
                break
            if time.time() - t0 > timeout_s:
                status = f"timeout after {timeout_s:.0f}s"
                break
            time.sleep(2.0)
    finally:
        for p in procs.values():
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
                try:
                    p.wait(10)
                except subprocess.TimeoutExpired:
                    p.kill()
        for f in logs.values():
            f.close()
    codes = {k: p.returncode for k, p in procs.items()}
    if status == "ok" and any(c != 0 for c in codes.values()):
        status = f"nonzero exit codes {codes}"
    wall = time.time() - t0
    print(f"[{case.parent.name} {case.name}] {status} in {wall:.0f}s")
    return {"status": status, "exit_codes": codes, "wall_s": wall}


# ------------------------------------------------------------ extraction
def _rel(num, ref, weights=None):
    num = np.asarray(num, float); ref = np.asarray(ref, float)
    w = np.ones(num.shape[0]) if weights is None else np.asarray(weights, float)
    d = np.sqrt(np.sum(w[:, None] * (num - ref).reshape(num.shape[0], -1) ** 2))
    n = np.sqrt(np.sum(w[:, None] * ref.reshape(ref.shape[0], -1) ** 2))
    return float(d / n) if n > 0 else float("nan"), float(d)


def extract_case(cfg: dict, prep: dict) -> dict:
    case: Path = prep["case"]
    lev = prep["level"]
    manifest = json.loads((case / "mms_manifest.json").read_text())
    if manifest["level"] != json.loads(json.dumps(lev)):
        raise RuntimeError(f"case manifest level {manifest['level']} differs from {lev}")
    T = MMSTarget.from_manifest(manifest["target"])
    # One evaluation time shared by every level: the fluid's last callback is at
    # t_f - dt_r (level dependent); t_c = t_f - dt_0 is a step time at all levels.
    t_c = float(cfg["coupled"]["final_time"]) - float(cfg["coupled"]["base"]["dt"])
    t_startup = float(cfg["coupled"].get("startup_window", 0.2)) * float(cfg["coupled"]["final_time"])
    b = T.span
    n = lev["n_span"]
    dy = b / n
    y_c = (np.arange(n) + 0.5) * dy
    y_nodes = np.arange(n + 1) * dy
    hist = [json.loads(l) for l in open(case / "fluid_mms_history.jsonl") if l.strip()]
    if len(hist) != lev["nsteps"]:
        raise RuntimeError(f"fluid history has {len(hist)} records, expected {lev['nsteps']}")
    grid = eulerian_grid(cfg)
    rows = []
    for rec in hist:
        t = float(rec["time_s"])
        g_ex = T.gamma(y_c, t)
        e_g, a_g = _rel(np.asarray(rec["gamma"])[:, None], g_ex[:, None])
        F_ex = T.panel_forces(y_nodes, t)
        F_num = np.asarray(rec["force"])
        e_F, a_F = _rel(F_num, F_ex)
        e_Fz, _ = _rel(F_num[:, 2:3], F_ex[:, 2:3])
        cp_ex = T.cp_point(y_c, t)
        disp_cp = cp_ex - T.cp_point(y_c, 0.0)
        cp_err = np.asarray(rec["cp"]) - cp_ex
        le_ex = T.surface_point(0.0 * y_nodes, y_nodes, t)
        te_ex = T.surface_point(T.chord + 0.0 * y_nodes, y_nodes, t)
        edge_err = np.vstack([np.asarray(rec["le_nodes"]) - le_ex, np.asarray(rec["te_nodes"]) - te_ex])
        disp_edge = np.vstack([le_ex - T.surface_point(0.0 * y_nodes, y_nodes, 0.0),
                               te_ex - T.surface_point(T.chord + 0.0 * y_nodes, y_nodes, 0.0)])
        rms = lambda a: float(np.sqrt(np.mean(np.sum(a ** 2, 1))))
        rel_or_nan = lambda num, ref: num / ref if ref > 1e-12 else float("nan")
        row = {"step": rec["step"], "time_s": t,
               "e_gamma": e_g, "abs_gamma": a_g, "ref_gamma": float(np.linalg.norm(g_ex)),
               "e_force": e_F, "abs_force": a_F, "ref_force": float(np.linalg.norm(F_ex)), "e_force_z": e_Fz,
               "e_cp_geometry": rel_or_nan(rms(cp_err), rms(disp_cp)), "abs_cp_geometry": rms(cp_err),
               "ref_cp_geometry": rms(disp_cp),
               "e_edge_geometry": rel_or_nan(rms(edge_err), rms(disp_edge)), "abs_edge_geometry": rms(edge_err),
               "ref_edge_geometry": rms(disp_edge),
               "lift_num": float(F_num[:, 2].sum()), "lift_exact": float(F_ex[:, 2].sum()),
               "dynamic_count": rec["particles"]["dynamic_count"], "sigma_min": rec["particles"]["sigma_min"],
               "sigma_max": rec["particles"]["sigma_max"]}
        if rec.get("vvpm_cp") is not None and t > 0:
            uw_ex = T.ring_fields(cp_ex, t)[0]
            row["e_vvpm_cp"] = _rel(np.asarray(rec["vvpm_cp"]), uw_ex)[0]
        if "grid_u_total" in rec:
            uw, _, om, _, _ = T.ring_fields(grid, t)
            ub, _ = T.wing_static_field(grid, t)
            # Normalised by the induced velocity (U_inf cancels in the error).
            row["e_grid_u_total"] = _rel(np.asarray(rec["grid_u_total"]) - T.uinf[None, :], uw + ub)[0]
            row["e_grid_u_ring"] = _rel(np.asarray(rec["grid_u_dynamic"]), uw)[0]
            row["e_grid_omega"] = _rel(np.asarray(rec["grid_omega"]), om)[0]
        rows.append(row)
    import csv
    with open(case / "solid_mms_history.csv") as fp:
        solid = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(fp)]
    if len(solid) != lev["nsteps"]:
        raise RuntimeError(f"solid history has {len(solid)} rows, expected {lev['nsteps']}")
    pick = [r for r in rows if abs(r["time_s"] - t_c) < 1e-9]
    spick = [r for r in solid if abs(r["time_s"] - t_c) < 1e-9]
    if len(pick) != 1 or len(spick) != 1:
        raise RuntimeError(f"common evaluation time t_c={t_c} not found in the fluid/solid histories")
    final = pick[0]
    s_final = spick[0]
    out = {"level": lev, "evaluation_time_s": t_c, "startup_window_s": t_startup,
           "fluid_rows": rows, "solid_rows": solid,
           "final": {**{k: final[k] for k in final if k.startswith("e_")},
                     **{f"solid_{k}": s_final[k] for k in ("e_u", "e_v", "e_w", "e_theta_x", "e_theta_y",
                                                         "e_w_h1", "e_theta_h1")}},
           "time_max": {}}
    # L-infinity in time: max_t ||e(t)|| / max_t ||exact(t)|| (well conditioned
    # although q* -> 0 as t -> 0, unlike a max of instantaneous relative errors).
    late = [r for r in rows if r["time_s"] >= t_startup - 1e-12]
    for k in ("gamma", "force", "cp_geometry", "edge_geometry"):
        ref = max(r[f"ref_{k}"] for r in rows)
        out["time_max"][f"e_{k}"] = float(max(r[f"abs_{k}"] for r in rows) / ref)
        # Same norm after the start-up transient of the relaxed circulation.
        out["time_max"][f"e_{k}_after_startup"] = float(max(r[f"abs_{k}"] for r in late) / ref)
    for k, nk in (("w", "norm_w"), ("theta_x", "norm_theta"), ("theta_y", "norm_theta"), ("u", "norm_u")):
        out["time_max"][f"solid_e_{k}"] = float(max(r[f"abs_{k}"] for r in solid) / max(r[nk] for r in solid))
    # t = 0: the surface velocity vanishes (S'(0) = 0) and no time step has been
    # taken, so these isolate the lifting-line spatial discretization.
    out["final"]["t0_e_gamma"] = rows[0]["e_gamma"]
    out["final"]["t0_e_force"] = rows[0]["e_force"]
    grid_rows = [r for r in rows if "e_grid_omega" in r and abs(r["time_s"] - t_c) < 1e-9]
    if len(grid_rows) != 1:
        raise RuntimeError(f"no Eulerian-grid snapshot at t_c={t_c}; output_every must divide the steps to t_c")
    out["final"].update({k: grid_rows[0][k] for k in ("e_grid_u_total", "e_grid_u_ring", "e_grid_omega")})
    dump_json(case / "case_errors.json", out)
    return out


# ------------------------------------------------------------- studies
FINAL_KEYS = ("t0_e_gamma", "t0_e_force", "solid_e_w", "solid_e_theta_x", "solid_e_theta_y", "solid_e_u", "e_gamma", "e_force",
              "e_cp_geometry", "e_edge_geometry", "e_vvpm_cp", "e_grid_u_total", "e_grid_u_ring", "e_grid_omega")


def finite_term_visibility(cfg: dict, variant: str, out_root: Path) -> None:
    """Share of the solid source that only the finite-rotation terms produce (rotation_model finite
    variants; coarsest mesh, t = t_f/4 .. t_f), written to <variant>/term_visibility.json."""
    spec = variant_spec(cfg, variant)
    if str(spec["solid"].get("rotation_model", "small")).lower() != "finite":
        return
    try:
        import study_structural as ss
        from solid_source import PlateMMS
        cfg_v = variant_config(cfg, variant)
        lev = level_parameters(cfg_v, 1)
        T = MMSTarget.from_config(cfg_v, config_dir_of(cfg_v))
        model, s = ss._model(cfg_v, lev["nx"], lev["ny"], lev["dt"], 0.0, 0.0,
                             quad=int(cfg["structural"]["quadrature_degree"]), solid_over=spec["solid"])
        mms = PlateMMS(T, model, s, int(cfg["structural"]["quadrature_degree"]), load_mode=None)
        tf = float(cfg["coupled"]["final_time"])
        vis = [mms.term_visibility(tf * (j + 1) / 4.0) for j in range(4)]
        (out_root / variant).mkdir(parents=True, exist_ok=True)
        dump_json(out_root / variant / "term_visibility.json", vis)
        print(f"[{variant}] finite-rotation term visibility at t_f: {vis[-1]}")
    except Exception as exc:  # noqa: BLE001  (diagnostic only)
        print(f"[{variant}] term visibility not computed: {exc}")


def run_study(cfg: dict, out_root: Path, variants=None, levels=None, launch=True) -> dict:
    c = cfg["coupled"]
    variants = variants or c["variants"]
    summary_path = out_root / "coupled_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for variant in variants:
        results = []
        var_levels = levels or c.get("variant_levels", {}).get(variant, c["levels"])
        # Remove level directories from earlier runs that are not part of this
        # run, so stale (e.g. pre-fix) artefacts cannot be mixed into the report.
        if launch and (out_root / variant).exists():
            for d in (out_root / variant).glob("level_*"):
                if d.is_dir() and d.name not in {f"level_{int(r)}" for r in var_levels}:
                    shutil.rmtree(d)
        if launch:
            finite_term_visibility(cfg, variant, out_root)
        for r in var_levels:
            prep = prepare_case(cfg, int(r), variant, out_root)
            st = run_case(prep, float(c["timeout_s"])) if launch else {"status": "not launched"}
            entry = {"r": int(r), **st}
            if st["status"] == "ok":
                try:
                    entry["errors"] = extract_case(cfg, prep)
                except Exception as exc:  # noqa: BLE001
                    entry["status"] = f"extraction failed: {exc}"
            results.append(entry)
            dump_json(out_root / variant / "levels.json", [{k: v for k, v in e.items() if k != "errors"} for e in results])
            if entry["status"] != "ok":
                print(f"[{variant} L{r}] stopping refinement: {entry['status']}")
                break
        summary[variant] = report_variant(cfg, out_root / variant, variant, results)
        dump_json(summary_path, summary)
    return summary


def report_variant(cfg, out: Path, variant, results) -> dict:
    ok = [e for e in results if e["status"] == "ok"]
    rep = {"levels": [{k: v for k, v in e.items() if k != "errors"} for e in results]}
    if len(ok) < 2:
        rep["status"] = "INCOMPLETE"
        return rep
    scale = [1.0 / e["r"] for e in ok]
    exp = float(cfg["coupled"]["expected_order"])
    cols = {}
    for k in FINAL_KEYS:
        vals = [e["errors"]["final"].get(k, float("nan")) for e in ok]
        if any(np.isfinite(vals)) and any(abs(v) > 0 for v in vals if np.isfinite(v)):
            cols[k] = vals
    tmax = {f"max_t {k}": [e["errors"]["time_max"][k] for e in ok] for k in ok[0]["errors"]["time_max"]
            if any(e["errors"]["time_max"][k] > 0 for e in ok)}
    exp_of = lambda k: 2.0 if k.startswith("t0_") else exp
    ver = {k: verdict(scale, v, exp_of(k)) for k, v in {**cols, **tmax}.items()}
    write_table(out / "coupled_convergence_final_time.csv", "1/r", scale, cols,
                extra={"r": [e["r"] for e in ok], "n_span": [e["errors"]["level"]["n_span"] for e in ok],
                       "dt": [e["errors"]["level"]["dt"] for e in ok], "h_particle": [e["errors"]["level"]["h"] for e in ok],
                       "particles": [e["errors"]["fluid_rows"][-1]["dynamic_count"] for e in ok]})
    write_table(out / "coupled_convergence_time_max.csv", "1/r", scale, tmax)
    groups = {"solid": [k for k in cols if k.startswith("solid_")],
              "interface": [k for k in cols if k in ("t0_e_gamma", "t0_e_force", "e_gamma", "e_force", "e_cp_geometry",
                                                     "e_edge_geometry", "e_vvpm_cp")],
              "fluid_field": [k for k in cols if k.startswith("e_grid")]}
    for g, keys in groups.items():
        if keys:
            plot_convergence(out / f"coupled_{g}", scale, {k: cols[k] for k in keys},
                             {"coupled": exp, "t=0 spatial": 2.0} if g == "interface" else exp,
                             "1/r  (n_span, mesh ~ r; dt ~ 1/r; h_particle ~ r^-1/2)",
                             f"Coupled MMS [{variant}]: {g} errors at t_c = t_f - dt_0")
    plot_time_histories(out, variant, ok)
    print_table(f"coupled MMS [{variant}] final-time errors", "1/r", scale, cols, ver)
    rep.update({"scale": scale, "final_time_errors": cols, "time_max_errors": tmax, "verdicts": ver})
    return rep


def plot_time_histories(out: Path, variant, ok) -> None:
    if os.environ.get("MMS_PLOTS", "1").strip().lower() in ("0", "false", "no", "off"):
        return  # per-study plots off (studies/mms/run.sh: paper figure only)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [("e_gamma", "bound circulation"), ("e_force", "panel force"), ("e_cp_geometry", "CP geometry"),
            ("solid_e_w", "plate w (L2)")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (k, label) in zip(axes.ravel(), keys):
        for e in ok:
            if k.startswith("solid_"):
                rows = e["errors"]["solid_rows"]; kk = k[len("solid_"):]
                ax.semilogy([r["time_s"] for r in rows], [max(r[kk], 1e-300) for r in rows], label=f"r={e['r']}")
            else:
                rows = e["errors"]["fluid_rows"]
                ax.semilogy([r["time_s"] for r in rows], [max(r[k], 1e-300) for r in rows], label=f"r={e['r']}")
        ax.set_title(f"{label} relative error", fontsize=9); ax.set_xlabel("t [s]"); ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle(f"Coupled MMS [{variant}] error histories", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "coupled_error_histories.png", dpi=140)
    fig.savefig(out / "coupled_error_histories.pdf")
    plt.close(fig)

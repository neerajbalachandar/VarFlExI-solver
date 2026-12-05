# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # VarFlExI method of manufactured solutions (paper Sec. 6-7, Tables 7-12, Fig. 5)
#
# Reads the outputs of `verification/mms_2/run_mms.py --config studies/mms/mms_config.yaml`
# under `studies/mms/results/` and writes
#
# * no figures by default: the paper Fig. 5 is made by `studies/paper/paper_results.py`
#   (set VARFLEXI_DIAGNOSTICS=1 for a copy in `figures/`);
# * `tables/table7_mms_parameters.tex` (manufactured solution and geometry),
#   `table8_refinement.tex` (refinement paths, expected orders),
#   `table9_structural.tex`, `table10_transfer.tex`, `table11_vpm.tex`,
#   `table12_coupled.tex`: every cell is "error (observed order)" against the
#   next-coarser level; the coarsest level has "--" for the order, a study that
#   was not run is marked "not run".
#
# Observed orders are p_k = ln(e_{k-1}/e_k) / ln(h_{k-1}/h_k); the last row of
# every block is the least-squares slope over all levels.

# %%
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()
STUDY = HERE.parent if HERE.name == "analysis" else HERE
ROOT = STUDY.parent.parent
sys.path.insert(0, str(STUDY.parent / "common"))
sys.path.insert(0, str(ROOT / "verification" / "mms_2"))
import varflexi_post as vp  # noqa: E402
from target import MMSTarget, config_dir_of  # noqa: E402

import matplotlib  # noqa: E402

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

vp.set_style()
CFG = yaml.safe_load((STUDY / "mms_config.yaml").read_text())
RES = ROOT / CFG["output_dir"]
FIG = STUDY / "figures"
TAB = STUDY / "tables"
TAB.mkdir(exist_ok=True)
T = MMSTarget.from_config(CFG)
BASE = {g: yaml.safe_load((config_dir_of(CFG) / f"{g}_params.yaml").read_text()) for g in ("solid", "fluid", "coupling")}
NOT_RUN = "not run"


def orders(h, e):
    h, e = np.asarray(h, float), np.asarray(e, float)
    out = [np.nan]
    for k in range(1, len(h)):
        ok = e[k - 1] > 0 and e[k] > 0 and np.isfinite(e[k - 1]) and np.isfinite(e[k])
        out.append(math.log(e[k - 1] / e[k]) / math.log(h[k - 1] / h[k]) if ok else np.nan)
    return np.array(out)


def ls_order(h, e):
    h, e = np.asarray(h, float), np.asarray(e, float)
    ok = np.isfinite(e) & (e > 0)
    return float(np.polyfit(np.log(h[ok]), np.log(e[ok]), 1)[0]) if ok.sum() >= 2 else np.nan


def cell(e, p):
    if not np.isfinite(e):
        return "--"
    s = f"{e:.2e}".replace("e-0", "e-").replace("e+0", "e+")
    m, x = s.split("e")
    s = f"${m}\\times10^{{{int(x)}}}$"
    return f"{s} (--)" if not np.isfinite(p) else f"{s} ({p:.2f})"


def read(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


# %% [markdown]
# ## Table 7: manufactured solution and the geometry it is placed in
#
# Geometry and material come from `studies/common/baseline` (paper Table 3).
# The placement check confirms that the vortex ring stays clear of the plate
# and inside the Eulerian box for b = 0.80 m, c = 0.12 m.

# %%
def placement_check() -> dict:
    R = float(T.ring["radius"])
    tf = float(CFG["coupled"]["final_time"])
    tc = tf - float(CFG["coupled"]["base"]["dt"])
    ts = np.linspace(0.0, tf, 301)
    xs, ys = np.meshgrid(np.linspace(0, T.chord, 25), np.linspace(0, T.span, 161))
    gap = min(np.linalg.norm(T.surface_point(xs.ravel(), ys.ravel(), t) - T.ring_center(t), axis=1).min() - R for t in ts)
    lo = np.array([b[0] for b in CFG["coupled"]["grid"]["bounds"]])
    hi = np.array([b[1] for b in CFG["coupled"]["grid"]["bounds"]])
    c0, ctc = T.ring_center(0.0), T.ring_center(tc)
    return {
        "ring_support_to_plate_min_gap_m": gap,
        "ring_centre_y_over_b": c0[1] / T.span,
        "ring_support_to_tip_m": T.span - (c0[1] + R),
        "ring_over_LE_s": (0.0 - c0[0]) / T.uinf[0],
        "ring_over_TE_s": (T.chord - c0[0]) / T.uinf[0],
        "ring_centre_x_at_tc_minus_TE_m": ctc[0] - T.chord,
        "ring_support_inside_box_at_tc": bool(np.all(ctc - R >= lo) and np.all(ctc + R <= hi)),
        "box_margin_min_m": float(min((ctc - R - lo).min(), (hi - ctc - R).min())),
        "box_to_tip_m": T.span - hi[1],
        "box_above_plate_m": lo[2],
        "seed_lattice_min_z_m": c0[2] - R - float(T.ring.get("seed_margin", 0.0)),
    }


FIN = CFG["structural"].get("finite")
FIN_S = {**CFG["target"]["structure"], **(FIN or {}).get("structure", {}), **((FIN or {}).get("spatial", {}).get("structure", {}))}
FIN_T = {**FIN_S, **((FIN or {}).get("temporal", {}).get("structure", {}))}
FIN_C = CFG["coupled"].get("variant_overrides", {}).get("two_way_finite", {}).get("structure")
check = placement_check()
pd.Series(check).to_csv(TAB / "mms_placement_check.csv", header=["value"])
s, st, ci, rg = BASE["solid"], CFG["target"]["structure"], CFG["target"]["circulation"], CFG["target"]["ring"]
rows7 = [
    ("Plate", "span $b$ / chord $c$", f"{T.span:g} m / {T.chord:g} m"),
    ("", "thickness $h$ ($h/c$)", f"{float(s['thickness_ratio']) * T.chord * 1e3:.1f} mm ({float(s['thickness_ratio']):g})"),
    ("", "$E$, $\\nu_s$, $\\rho_s$", f"{float(s['E']) / 1e9:g} GPa, {float(s['nu']):g}, {float(s['rho_s']):g} kg/m$^3$"),
    ("", "$\\eta_m$, $\\eta_k$", f"{float(s['eta_m']):g} s$^{{-1}}$, {float(s['eta_k']):g} s"),
    ("", "$\\rho_\\infty$ ($\\alpha_m$, $\\alpha_f$)", f"{float(s['alpha_inf']):g} ({float(s['alpha_m']):.4f}, {float(s['alpha_f']):.4f})"),
    ("Flow", "$U_\\infty$, $\\rho$, $\\alpha$", f"{T.vinf:g} m/s, {T.rho_air:g} kg/m$^3$, {T.aoa_deg:g}$^\\circ$"),
    ("", "$x_{bv} = c/4$, $x_{cp} = 3c/4$", f"{T.x_bv:g} m, {T.x_cp:g} m"),
    ("", "$\\sigma_{surf} = 0.0025\\,b$", f"{T.sigma_surface * 1e3:.2f} mm"),
    ("$q^*$", "$S(t) = 1-\\cos\\Omega t$, $\\Omega$", f"{float(st['omega']):g} rad/s"),
    ("", "$\\theta_0$, $a_u$, $\\varepsilon_s$", f"{float(st['theta0']):g} rad, {float(st['a_u']):g}, {float(st['eps_shear']):g} rad"),
    ("plate spatial", "$\\Theta(y)$", "$\\theta_0[1-\\cos(\\pi y/(2b))]$"),
    *([("finite rotations", "section rotation $\\phi$, director", "$\\theta_0 Z(y/b) S(t)$, normal to the deformed surface"),
       ("", "spatial: $\\theta_0$, $a_u$, $\\varepsilon_s$",
        f"{FIN_S['theta0']:g} rad, {FIN_S['a_u']:g}, {FIN_S['eps_shear']:g} rad (at $S = 2$)"),
       ("", "temporal: $\\Omega$, damping", f"{FIN_T['omega']:g} rad/s, $\\eta_m = \\eta_k = 0$"),
       *([("", "coupled two-way: $\\theta_0$", f"{FIN_C['theta0']:g} rad")] if FIN_C else [])] if FIN else []),
    ("", "max $|w^*|$ (TE tip)", f"{2 * float(st['theta0']) * 0.75 * T.chord * 1e3:.2f} mm"),
    ("$\\Gamma^*$", "$G_0$, $a$, $\\Omega_g$, $\\phi$, $\\beta$",
     f"{ci['G0']:g} m$^2$/s, {ci['a']:g}, {ci['omega']:g} rad/s, {ci['phase']:g}, {ci['beta']:g}"),
    ("$\\omega^*$ ring", "$\\rho_0$, radius $R$", f"{rg['rho0']:g}, {rg['radius']:g} m"),
    ("", "centre $c_0$ ($y/b$)", f"({', '.join(f'{v:g}' for v in rg['center0'])}) m ({check['ring_centre_y_over_b']:.2f})"),
    ("", "moment amplitude, $\\Omega_m$", f"({', '.join(f'{v:g}' for v in rg['moment_amplitude'])}), {rg['moment_omega']:g} rad/s"),
    ("", "min gap ring support -- plate", f"{check['ring_support_to_plate_min_gap_m'] * 1e3:.1f} mm"),
    ("", "ring over plate (LE -- TE)", f"{check['ring_over_LE_s'] * 1e3:.1f} -- {check['ring_over_TE_s'] * 1e3:.1f} ms"),
    ("Eulerian box", "bounds [m]", " $\\times$ ".join(f"[{a:g}, {b:g}]" for a, b in CFG["coupled"]["grid"]["bounds"])),
    ("", "nodes", " $\\times$ ".join(str(n) for n in CFG["coupled"]["grid"]["nodes"])),
]
vp.latex_table(pd.DataFrame(rows7, columns=["", "quantity", "value"]), TAB / "table7_mms_parameters.tex",
               caption="Manufactured solution and baseline geometry (paper Table 3) of the MMS.",
               label="tab:mms_parameters")
pd.DataFrame(rows7, columns=["group", "quantity", "value"])

# %% [markdown]
# ## Table 8: refinement paths and expected orders

# %%
c = CFG["coupled"]
lv = [int(r) for r in c.get("variant_levels", {}).get("two_way", c["levels"])]
lv_other = [int(r) for r in c["levels"]]
rows8 = [
    ("scalar gen.-$\\alpha$", "$\\Delta t$ = " + ", ".join(f"{d:g}" for d in CFG["structural"]["scalar_check"]["dts"]), "rel. error", "2"),
    ("plate, spatial", "mesh " + ", ".join(f"{a}$\\times${b}" for a, b in CFG["structural"]["spatial"]["meshes"])
     + f"; target {CFG['structural']['spatial'].get('target_shape', 'twist')}",
     "$L^2$ / $H^1$", "3 / 2"),
    ("plate, temporal", f"mesh {CFG['structural']['temporal']['mesh'][0]}$\\times${CFG['structural']['temporal']['mesh'][1]}, "
     "$\\Delta t$ = " + ", ".join(f"{d:g}" for d in CFG["structural"]["temporal"]["dts"]), "$L^2$", "2"),
    *([("plate, spatial, finite rot.", "mesh " + ", ".join(f"{a}$\\times${b}" for a, b in FIN["spatial"]["meshes"]),
        "$L^2$ / $H^1$", "3 / 2"),
       ("plate, temporal, finite rot.", f"mesh {FIN['temporal']['mesh'][0]}$\\times${FIN['temporal']['mesh'][1]}, "
        "$\\Delta t$ = " + ", ".join(f"{d:g}" for d in FIN["temporal"]["dts"]), "successive differences", "2")]
      if FIN else []),
    ("transfer", "$N_{span}$ = " + ", ".join(str(n) for n in CFG["transfer"]["levels"]) + "; mesh $N/2\\times 2N$",
     "plate response / LE-TE", "2"),
    ("rVPM, spatial", "$h$ = " + ", ".join(f"{h:g}" for h in CFG["vpm"]["spatial"]["h"])
     + f", $\\sigma \\propto h^{{{CFG['vpm']['spatial'].get('sigma_exponent', 1.0):g}}}$",
     "Eulerian $u$, $\\omega$", f"{CFG['vpm']['spatial']['expected_order']:g}"),
    ("rVPM, temporal", "$\\Delta t$ = " + ", ".join(f"{d:g}" for d in CFG["vpm"]["temporal"]["dts"]), "successive differences", "3"),
    ("coupled", f"two-way $r$ = {', '.join(map(str, lv))}; diagnostics $r$ = {', '.join(map(str, lv_other))}: "
     f"$N_{{span}} = {c['base']['n_span']}r$, mesh ${c['base']['nx']}r\\times{c['base']['ny']}r$, "
     f"$\\Delta t = {c['base']['dt']:g}/r$, $h = {c['base']['h']:g}\\,r^{{-1/2}}$", "all fields", "1 ($t=0$: 2)"),
]
vp.latex_table(pd.DataFrame(rows8, columns=["study", "refinement", "measured", "expected order"]),
               TAB / "table8_refinement.tex", caption="MMS refinement paths and expected orders.",
               label="tab:mms_refinement")


# %% [markdown]
# ## Convergence tables 9-12

# %%
def block(df: pd.DataFrame | None, scale: str, level_cols: list[tuple[str, str]], err_cols: list[tuple[str, str]],
          title: str, n_levels: int) -> pd.DataFrame:
    """Rows = levels (+ least-squares row); cells "error (order)"."""
    if df is None or df.empty:
        rows = [{"block": title, **{lab: (NOT_RUN if i == 0 else "") for lab, _ in level_cols},
                 **{lab: NOT_RUN for lab, _ in err_cols}} for i in range(1)]
        return pd.DataFrame(rows)
    h = df[scale].to_numpy(float)
    rows = []
    ords = {col: orders(h, df[col].to_numpy(float)) for _, col in err_cols if col in df}
    for k in range(len(df)):
        rec = {"block": title if k == 0 else ""}
        for lab, col in level_cols:
            v = df[col].iloc[k]
            rec[lab] = f"{v:g}" if isinstance(v, (int, float, np.floating, np.integer)) else str(v)
        for lab, col in err_cols:
            rec[lab] = cell(float(df[col].iloc[k]), ords[col][k]) if col in df else "--"
        rows.append(rec)
    rec = {"block": "", **{lab: "" for lab, _ in level_cols}}
    rec[level_cols[0][0]] = "LS order"
    for lab, col in err_cols:
        rec[lab] = f"{ls_order(h, df[col]):.2f}" if col in df else "--"
    rows.append(rec)
    return pd.DataFrame(rows)


def write_blocks(blocks: list[pd.DataFrame], path: Path, caption: str, label: str) -> None:
    """One booktabs table with several blocks (each block has its own header row)."""
    # table* + \resizebox (graphicx) so the wide coupled/plate blocks fit the text width.
    lines = ["\\begin{table*}[t]", "\\centering", "\\small", f"\\caption{{{caption}}}", f"\\label{{{label}}}"]
    for b in blocks:
        cols = list(b.columns)
        lines += ["\\resizebox{\\ifdim\\width>\\textwidth\\textwidth\\else\\width\\fi}{!}{%",
                  f"\\begin{{tabular}}{{{'l' * len(cols)}}}", "\\toprule",
                  " & ".join(c if c != "block" else "" for c in cols) + " \\\\", "\\midrule"]
        for _, r in b.iterrows():
            lines.append(" & ".join(str(r[c]) for c in cols) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}}", "\\par\\medskip"]
    lines.append("\\end{table*}")
    path.write_text("\n".join(lines) + "\n")


S = RES / "structural"
sc = read(S / "scalar_genalpha_production.csv")
sp = read(S / "structural_spatial.csv")
tm = read(S / "structural_temporal_production_alpha.csv")
t9 = [
    block(sc, "dt", [("$\\Delta t$ [s]", "dt")], [("rel. error", "rel_err")], "scalar gen.-$\\alpha$", 5),
    block(sp, "h_span", [("$h = b/N_y$ [m]", "h_span")],
          [("$u$ ($L^2$)", "e_u"), ("$w$ ($L^2$)", "e_w"), ("$\\theta_x$ ($L^2$)", "e_theta_x"),
           ("$\\theta_y$ ($L^2$)", "e_theta_y"), ("$w$ ($H^1$)", "e_w_h1"), ("$\\theta$ ($H^1$)", "e_theta_h1")],
          "plate, spatial", 4),
    block(sp, "h_span", [("$h = b/N_y$ [m]", "h_span")],
          [("P2 projection $u$ ($L^2$)", "projection_e_u"),
           ("P2 projection $\\theta_y$ ($L^2$)", "projection_e_theta_y"),
           ("P2 projection $w$ ($H^1$)", "projection_e_w_h1")],
          "target projection (spatial order check)", 4),
    block(tm, "dt", [("$\\Delta t$ [s]", "dt")], [("$u$ ($L^2$)", "e_u"), ("$w$ ($L^2$)", "e_w"),
                                                  ("$\\theta_y$ ($L^2$)", "e_theta_y")], "plate, temporal", 4),
]
spf = read(S / "structural_spatial_finite.csv")
tmf = read(S / "structural_temporal_finite_production_alpha.csv")
tmf_sc = read(S / "structural_temporal_finite_production_alpha_selfconvergence.csv")
if FIN:
    t9 += [
        block(spf, "h_span", [("$h = b/N_y$ [m]", "h_span")],
              [("$u$ ($L^2$)", "e_u"), ("$w$ ($L^2$)", "e_w"), ("$\\theta_x$ ($L^2$)", "e_theta_x"),
               ("$\\theta_y$ ($L^2$)", "e_theta_y"), ("$w$ ($H^1$)", "e_w_h1"), ("$\\theta$ ($H^1$)", "e_theta_h1")],
              "plate, spatial, finite rotations", 4),
        block(tmf, "dt", [("$\\Delta t$ [s]", "dt")], [("$u$ ($L^2$)", "e_u"), ("$w$ ($L^2$)", "e_w"),
                                                       ("$\\theta_x$ ($L^2$)", "e_theta_x"), ("$\\theta_y$ ($L^2$)", "e_theta_y")],
              "plate, temporal, finite rotations (vs $q^*$)", 5),
        block(tmf_sc, "dt", [("$\\Delta t$ [s]", "dt")], [("$u$", "d_u"), ("$w$", "d_w"), ("$\\theta_x$", "d_theta_x"),
                                                          ("$\\theta_y$", "d_theta_y")],
              "plate, temporal, finite rotations (successive $\\Delta t$)", 4),
    ]
write_blocks(t9, TAB / "table9_structural.tex",
             "Plate MMS (relative errors; observed order against the next-coarser level in parentheses). "
             "P2 projection errors isolate the approximation-space rates from nonlinear solve superconvergence.",
             "tab:mms_structural")

TR = RES / "transfer"
t10 = []
FORCE_MODES = (("crm", "CRM"), ("mc_crm", "MC-CRM"), ("mc_crm_mixed", "MC-CRM+$\\mu$"),
               ("line_mccrm", "MC-CRM$_\\ell$"), ("rbf", "RBF"), ("rbf_p2", "RBF (P2 trace)"))
DISP_MODES = (("crm", "CRM"), ("rbf", "RBF"), ("rbf_p2", "RBF (P2 trace)"), ("trace", "P2 trace"))
for mode, lab in FORCE_MODES:
    if not (TR / f"transfer_force_{mode}.csv").exists():
        continue
    t10.append(block(read(TR / f"transfer_force_{mode}.csv"), "h_panel", [("$b/N_{span}$ [m]", "h_panel")],
                     [("$w$", "e_response_w"), ("$\\theta$", "e_response_theta"), ("$u$", "e_response_u")],
                     f"force, {lab}", 4))
for mode, lab in DISP_MODES:
    if not (TR / f"transfer_displacement_{mode}.csv").exists():
        continue
    t10.append(block(read(TR / f"transfer_displacement_{mode}.csv"), "h_panel", [("$b/N_{span}$ [m]", "h_panel")],
                     [("LE", "e_le"), ("TE", "e_te")], f"displacement, {lab}", 4))
write_blocks(t10, TAB / "table10_transfer.tex",
             "Interface-transfer MMS: plate response to the transferred load (force) and LE/TE station "
             "displacement (geometry); relative errors (observed order).", "tab:mms_transfer")

V = RES / "vpm"
t11 = [
    block(read(V / "vpm_spatial.csv"), "h", [("$h$ [m]", "h"), ("$\\sigma$ [m]", "sigma"), ("particles", "particles")],
          [("$u$", "e_u"), ("$\\omega$", "e_omega"), ("$u$ (max)", "e_u_max"), ("$\\omega$ (max)", "e_omega_max")],
          "spatial", 5),
    block(read(V / "vpm_temporal_selfconvergence.csv"), "dt", [("$\\Delta t$ [s]", "dt")],
          [("$u$", "self_diff_u"), ("$\\omega$", "self_diff_omega")], "temporal (successive $\\Delta t$)", 3),
]
write_blocks(t11, TAB / "table11_vpm.tex",
             "Free-space rVPM MMS on the Eulerian grid: errors against the exact field (spatial) and differences "
             "of successive $\\Delta t$ (temporal); observed order in parentheses.", "tab:mms_vpm")


def coupled_frame(variant: str) -> pd.DataFrame | None:
    """Per-level errors from each level's case_errors.json (works with a single level too)."""
    recs = []
    for d in sorted((RES / "coupled" / variant).glob("level_*"), key=lambda p: int(p.name.split("_")[1])):
        f = d / "case_errors.json"
        if not f.exists():
            continue
        e = json.loads(f.read_text())
        lev = e["level"]
        rec = {"1/r": 1.0 / lev["r"], "r": lev["r"], "n_span": lev["n_span"], "mesh": f"{lev['nx']}x{lev['ny']}",
               "dt": lev["dt"], "h": lev["h"], **e["final"],
               **{f"max_t {k}": v for k, v in e["time_max"].items()}}
        recs.append(rec)
    return pd.DataFrame(recs) if recs else None


COUPLED_COLS = [("$\\Gamma$ ($t=0$)", "t0_e_gamma"), ("$\\Gamma$", "e_gamma"), ("$F$", "e_force"),
                ("CP geom.", "e_cp_geometry"), ("LE/TE geom.", "e_edge_geometry"), ("$w$", "solid_e_w"),
                ("$\\theta_y$", "solid_e_theta_y"), ("$u$", "solid_e_u"), ("$u_\\omega$ at CP", "e_vvpm_cp"),
                ("grid $u_\\omega$", "e_grid_u_ring"), ("grid $\\omega$", "e_grid_omega")]
variants = list(CFG["coupled"]["variants"])
coupled = {v: coupled_frame(v) for v in variants}
t12 = [block(coupled[v], "1/r", [("$r$", "r"), ("$N_{span}$", "n_span"), ("$\\Delta t$ [s]", "dt")], COUPLED_COLS,
             v.replace("_", " "), len(c.get("variant_levels", {}).get(v, c["levels"]))) for v in variants]
write_blocks(t12, TAB / "table12_coupled.tex",
             "Coupled FSI MMS at $t_c = t_f - \\Delta t_0$ (relative errors; observed order against the "
             "next-coarser level in parentheses; expected 1, and 2 at $t = 0$). "
             "\\emph{bc without surface velocity} is a negative control that must not converge.",
             "tab:mms_coupled")
for v, df in coupled.items():
    if df is not None:
        df.to_csv(TAB / f"coupled_{v}_errors.csv", index=False)


# %% [markdown]
# ## Fig. 5: convergence plots
#
# Errors against the relative refinement parameter (h/h_0, Delta t/Delta t_0 or
# 1/r) so that the spatial and temporal sequences of one solver share an axis;
# dashed/dotted lines are reference slopes.

# %%
# The paper Fig. 5 is written by studies/paper/paper_results.py (paper/figures/fig5_mms.pdf);
# here it is only a diagnostic copy (VARFLEXI_DIAGNOSTICS=1).
if vp.diagnostics_enabled():
    from fig5_plot import plot_fig5
    plot_fig5(RES, FIG)

# %% [markdown]
# ## Summary of observed orders (finest pair)

# %%
summary = []
for name, df, scale, cols in [
    ("scalar", sc, "dt", ["rel_err"]), ("plate spatial", sp, "h_span", ["e_u", "e_w", "e_theta_x", "e_theta_y", "e_w_h1", "e_theta_h1"]),
    ("plate target projection", sp, "h_span", ["projection_e_u", "projection_e_theta_y", "projection_e_w_h1"]),
    ("plate temporal", tm, "dt", ["e_u", "e_w", "e_theta_y"]),
    ("plate spatial, finite rotations", spf, "h_span", ["e_u", "e_w", "e_theta_x", "e_theta_y", "e_w_h1", "e_theta_h1"]),
    ("plate temporal, finite rotations (vs q*)", tmf, "dt", ["e_u", "e_w", "e_theta_x", "e_theta_y"]),
    ("plate temporal, finite rotations (successive dt)", tmf_sc, "dt", ["d_u", "d_w", "d_theta_x", "d_theta_y"]),
    *[(f"force {m}", read(TR / f"transfer_force_{m}.csv"), "h_panel", ["e_response_w", "e_response_theta", "e_response_u"]) for m in ("crm", "mc_crm", "mc_crm_mixed", "line_mccrm", "line_mccrm_p1", "rbf", "rbf_p2")],
    *[(f"displacement {m}", read(TR / f"transfer_displacement_{m}.csv"), "h_panel", ["e_le", "e_te"]) for m in ("crm", "rbf", "rbf_p2", "trace")],
    ("vpm spatial", read(V / "vpm_spatial.csv"), "h", ["e_u", "e_omega"]),
    ("vpm temporal", read(V / "vpm_temporal_selfconvergence.csv"), "dt", ["self_diff_u", "self_diff_omega"]),
    *[(f"coupled {v}", coupled[v], "1/r", [c for _, c in COUPLED_COLS]) for v in variants],
]:
    if df is None or len(df) < 2:
        summary.append({"study": name, "quantity": "", "finest_order": NOT_RUN if df is None else "1 level"})
        continue
    for c in cols:
        if c in df:
            o = orders(df[scale], df[c])
            summary.append({"study": name, "quantity": c, "finest_order": round(float(o[-1]), 3),
                            "ls_order": round(ls_order(df[scale], df[c]), 3)})
summary = pd.DataFrame(summary)
summary.to_csv(TAB / "mms_observed_orders.csv", index=False)
print(summary.to_string(index=False))
print("placement check:", json.dumps(check, indent=1))

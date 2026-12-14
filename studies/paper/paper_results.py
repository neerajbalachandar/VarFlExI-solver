# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.18.1
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # VarFlExI paper: every figure and table of the results sections
#
# This notebook (paired with `paper_results.py`) is the **only** place that writes paper
# figures and tables. It reads the results of the study folders and writes
#
# * `studies/paper/figures/` : `fig3_heathcote_tip_history`, `fig4_heathcote_amplitude_ratio`,
#   `fig4b_heathcote_phase_lag`, `fig5_mms`, `fig_time_complexity`,
#   `figA1_convergence` (Appendix A, conv_* sets), `fig_flutter` (U-sweep, revision plan P1); the legacy
#   `fig6_dt_tip_displacement`, `fig7_dt_lift`, `fig8_nspan_lift`, `fig9_pps_lift_drag` only if the old
#   paper_* sweeps were run (PDF for the manuscript + PNG preview);
# * `studies/paper/tables/` : `table3_baseline`, `table4_work_conservation`, `table4b_wc_refinement`,
#   `table4c_wc_consistency`, `table4d_wc_coupled`, `table5_heathcote`, `table5b_heathcote_results`,
#   `table5c_heathcote_numerics`, `table6_time_complexity`, `table6b_tc_exponents`, `table7_mms_orders`,
#   `table8_sweeps`, `tableA1_convergence_gci`, `tableA2_physical_stiffness`, `table8b_sweep_qois` (legacy),
#   `table9_reconstruction`, `table11_mms_parameters`, `table_flutter`, `table_finite_rotation_gate`
#   (`.tex`, plus `.csv` for the measured ones);
# * `studies/paper/tables/paper_results_report.md` : which item was written or skipped, and why.
#
# An item whose input results do not exist yet is **skipped** (no placeholder file, and an older
# copy is deleted so a stale figure is never left behind). Run headless with
# `./run.sh` in this folder, or `python paper_results.py [--smoke --out DIR]`.
# `--smoke` (or `PAPER_SMOKE=1`) draws the figures from the smoke sets into a scratch folder to
# test the pipeline; smoke output is never written to `studies/paper/`.

# %%
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import math
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

try:
    HERE = Path(__file__).resolve().parent
except NameError:                     # notebook
    HERE = Path.cwd().resolve()
STUDIES = HERE.parent
ROOT = STUDIES.parent
for p in (STUDIES / "common", STUDIES / "parameter_sweeps" / "analysis", STUDIES / "heathcote_validation" / "analysis",
          STUDIES / "mms" / "analysis", STUDIES / "flutter" / "analysis"):
    sys.path.insert(0, str(p))

import matplotlib  # noqa: E402

if "ipykernel" not in sys.modules:
    matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
import matplotlib.pyplot as plt  # noqa: E402

import varflexi_post as vp  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")
vp.set_style()

SMOKE = os.environ.get("PAPER_SMOKE", "0") == "1"
OUT = Path(os.environ["PAPER_OUT"]) if os.environ.get("PAPER_OUT") else None
if "ipykernel" not in sys.modules and __name__ == "__main__":
    _ap = argparse.ArgumentParser(description="Paper figures and tables (see the header of this file).")
    _ap.add_argument("--smoke", action="store_true", help="use the smoke sets (pipeline test only)")
    _ap.add_argument("--out", default=None, help="output folder (default: studies/paper; required with --smoke)")
    _a = _ap.parse_args()
    SMOKE = SMOKE or _a.smoke
    OUT = Path(_a.out) if _a.out else OUT
if SMOKE and (OUT is None or OUT.resolve() == HERE):
    raise SystemExit("--smoke needs --out <scratch folder>: smoke output must not go to studies/paper/")
OUT = (OUT or HERE).resolve()
FIG, TAB = OUT / "figures", OUT / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
REPORT: list[dict[str, str]] = []
print(f"mode: {'SMOKE (not results)' if SMOKE else 'paper'}; output: {OUT}")


def _forget(stem: str, folder: Path) -> None:
    for ext in (".pdf", ".png", ".tex", ".csv"):
        (folder / f"{stem}{ext}").unlink(missing_ok=True)


def done(item: str, path: Path | None, note: str = "") -> None:
    REPORT.append({"item": item, "status": "written" if path else "SKIPPED",
                   "file": str(path.relative_to(OUT)) if path else "", "note": note})
    print(f"[{'ok' if path else 'skip'}] {item}: {path.relative_to(OUT) if path else note}")


def skip(item: str, stem: str, folder: Path, why: str) -> None:
    _forget(stem, folder)
    done(item, None, why)


def save(fig, stem: str) -> Path:
    if SMOKE:
        for ax in fig.axes:
            ax.text(0.5, 0.5, "SMOKE TEST", transform=ax.transAxes, ha="center", va="center", fontsize=16,
                    color="0.6", alpha=0.3, rotation=20, zorder=0)
    p = vp.savefig(fig, FIG / stem)
    plt.close(fig)
    return p


def sci(v: float, digits: int = 1) -> str:
    """LaTeX scientific notation, e.g. 8.5\\times10^{-15}."""
    if v is None or not np.isfinite(v):
        return "--"
    if v == 0:
        return "$0$"
    e = int(math.floor(math.log10(abs(v))))
    m = v / 10 ** e
    if round(m, digits) >= 10:
        m, e = m / 10, e + 1
    return f"${m:.{digits}f}\\times10^{{{e}}}$"


def write_tex(stem: str, colspec: str, header: list[str], rows: list[list[str]], caption: str, label: str,
              wide: bool = False, groups: dict[int, str] | None = None) -> Path:
    """booktabs table; ``groups`` maps a row index to a \\midrule + group heading before it."""
    env = "table*" if wide else "table"
    lines = [f"\\begin{{{env}}}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for i, r in enumerate(rows):
        if groups and i in groups:
            if i > 0:
                lines.append("\\midrule")
            lines.append(f"\\multicolumn{{{len(header)}}}{{l}}{{\\emph{{{groups[i]}}}}} \\\\")
        lines.append(" & ".join(r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", f"\\end{{{env}}}", ""]
    p = TAB / f"{stem}.tex"
    p.write_text("\n".join(lines))
    return p


def yload(p: Path) -> dict:
    return yaml.safe_load(p.read_text()) if p.exists() else {}


BASE = {g: yload(STUDIES / "common" / "baseline" / f"{g}_params.yaml") for g in ("solid", "fluid", "coupling")}


def copy_table(item: str, src: Path, stem: str, why: str, allow_smoke: bool | None = None) -> None:
    """Copy a study's LaTeX table (and its .csv, if any) to the paper tables. A table whose caption says
    it was built from a smoke set is only accepted in --smoke mode."""
    allow_smoke = SMOKE if allow_smoke is None else allow_smoke
    if not src.exists():
        skip(item, stem, TAB, why)
        return
    text = src.read_text()
    if "SMOKE" in text.upper() and not allow_smoke:
        skip(item, stem, TAB, f"{src.relative_to(STUDIES)} was built from a smoke set; {why}")
        return
    (TAB / f"{stem}.tex").write_text(text)
    if src.with_suffix(".csv").exists():
        shutil.copyfile(src.with_suffix(".csv"), TAB / f"{stem}.csv")
    done(item, TAB / f"{stem}.tex", f"copied from {src.relative_to(STUDIES)}")

# %% [markdown]
# ## Table 3: baseline configuration (from `studies/common/baseline`)
#
# The generalized-alpha weights are those of the code (rho_inf = 0.9), not the 0.1/0.2 of the
# preprint.

# %%
def table3_baseline() -> Path:
    s, f, c = BASE["solid"], BASE["fluid"], BASE["coupling"]
    span, cr = float(s["span"]), float(s["root_chord"])
    h = float(s["thickness_ratio"]) * cr
    dt = float(c["total_time"]) / int(c["n_steps"])
    if c.get("force_transfer_mode") == "line_mccrm":
        force = r"MC-CRM$_\ell$"
    elif c.get("force_transfer_mode") == "crm" and c.get("crm_moment_conservative"):
        force = "MC-CRM" + (r"+$\mu$" if c.get("crm_mixed_moment_constraint") else "")
    else:
        force = str(c.get("force_transfer_mode")).upper()
    geom = {"crm": "CRM", "rbf": "RBF", "trace": "P2 trace"}.get(c.get("displacement_transfer_mode"), "?")
    L = [
        (r"$U_\infty$", f"{float(f['vinf']):.1f} m/s", "$b$", f"{span:.2f} m"),
        (r"$\rho_f$", f"{float(f['rho']):.1f} kg/m$^3$", r"$c_\mathrm{root},\,c_\mathrm{tip}$",
         f"{cr:.2f} m ($AR={span / cr:.2f}$)"),
        (r"$\nu_f$", sci(float(f["nu"])) + " m$^2$/s", "$h/c$", f"{float(s['thickness_ratio']):.2f} ($h={h:.4f}$ m)"),
        (r"$\alpha$", f"{float(f['aoa_deg']):.1f}$^\\circ$", "", ""),
        ("$E$", sci(float(s["E"])) + " Pa", r"$\eta_m$", f"{float(s['eta_m']):g} s$^{{-1}}$"),
        (r"$\nu_s$", f"{float(s['nu']):g}", r"$\eta_k$", sci(float(s["eta_k"])) + " s"),
        (r"$\rho_s$", f"{float(s['rho_s']):g} kg/m$^3$", r"$\kappa_\mathrm{shear}$", f"{float(s['kappa_shear']):g} (5/6)"),
        (r"$\alpha_m,\,\alpha_f$", f"{float(s['alpha_m']):.4f}, {float(s['alpha_f']):.4f}",
         r"$\rho_\infty$", f"{float(s['alpha_inf']):g}"),
        (r"$N_x\times N_y$", f"{s['nx']}$\\times${s['ny']} elements", r"$\Delta t$", f"{dt:g} s"),
        (r"$N_\mathrm{span}\times N_\mathrm{chord}$", f"{f['n_span']}$\\times${f['n_chord']} panels",
         r"$t_\mathrm{tot}$", f"{float(c['total_time']):g} s"),
        (r"$N_p^{(k)}-N_p^{(k-1)}$", f"{f['particles_per_step']} particle/step", "Load / geometry transfer",
         f"{force} / {geom}"),
        ("Plate kinematics", "moderate rotations (small)" if s.get("rotation_model", "small") == "small"
         else "finite rotations", "", ""),
    ]
    return write_tex("table3_baseline", "llll", ["Notation", "Nominal value", "Notation", "Nominal value"],
                     [list(r) for r in L],
                     "Physical, structural and nominal numerical parameters of the baseline configuration "
                     r"(generalized-$\alpha$ weights for $\rho_\infty=0.9$).", "tab:simulation_parameters", wide=True)


done("Table 3 (baseline)", table3_baseline())

# %% [markdown]
# ## Table 4: interface-transfer metrics (`studies/work_conservation`, operator verification)

# %%
WC = STUDIES / "work_conservation" / "tables" / "wc_table1_conservation.csv"
WC_ROWS = [("rbf", "rbf", r"Wendland C2 RBF (van Schie et al.)", "RBF"),
           ("crm", "crm", "CRM", "CRM"),
           ("mc_crm", "crm", "MC-CRM (ours)", "CRM"),
           ("mc_crm_mixed", "crm", r"MC-CRM+$\mu$ (ours)", "CRM"),
           ("line_mccrm", "crm", r"MC-CRM$_\ell$ (ours)", "CRM"),
           ("line_mccrm", "trace", r"MC-CRM$_\ell$ (ours)", "P2 trace"),
           ("rbf_p2", "rbf_p2", r"Wendland C2 RBF on the P2 trace", "RBF (P2 trace)")]


def table4_wc() -> Path | None:
    if not WC.exists():
        return None
    d = pd.read_csv(WC)
    rows, out = [], []
    for fo, go, lab, glab in WC_ROWS:
        r = d[(d.force_op == fo) & (d.geom_op == go)]
        if r.empty:
            continue
        r = r.iloc[0]
        rows.append([lab, glab, sci(r.e_F), sci(r.e_M), sci(r.e_W_rigid), sci(r.e_W_bend), sci(r.e_W_twist)])
        out.append({"loads": fo, "geometry": go, **{k: r[k] for k in ("e_F", "e_M", "e_W_rigid", "e_W_bend", "e_W_twist")}})
    pd.DataFrame(out).to_csv(TAB / "table4_work_conservation.csv", index=False)
    return write_tex("table4_work_conservation", "llccccc",
                     ["Loads", "Geometry", "$e_F$", "$e_M$", r"$e_W^\mathrm{rigid}$", r"$e_W^\mathrm{bend}$",
                      r"$e_W^\mathrm{twist}$"], rows,
                     r"Interface-transfer metrics on the Table~3 discretisation ($N_\mathrm{span}=80$, "
                     r"$50\times150$ plate). $e_F$: relative resultant-force residual; $e_M$: relative moment residual "
                     r"about the global origin; $e_W$: interface work defect of the geometry map relative to the "
                     r"reference work, for rigid motions (maximum over six modes, random loads), a bending and a twist "
                     r"field with an elliptic load.", "tab:work_conservation", wide=True)


p = table4_wc()
done("Table 4 (work conservation)", p, "" if p else "run work_conservation ./run.sh operator + --analyse-only")
WCT = STUDIES / "work_conservation" / "tables"
copy_table("Table 4b (work defect under refinement)", WCT / "wc_table2_refinement.tex", "table4b_wc_refinement",
           "run work_conservation --analyse-only")
copy_table("Table 4c (force-transfer consistency, MMS)", WCT / "wc_table4_consistency.tex", "table4c_wc_consistency",
           "run work_conservation --analyse-only")
copy_table("Table 4d (coupled interface energy balance)", WCT / "wc_table3_coupled.tex", "table4d_wc_coupled",
           "run work_conservation ./run.sh paper (set operators) + --analyse-only")

# %% [markdown]
# ## Heathcote validation: Table 5, Fig. 3, Fig. 4

# %%
import heathcote_analysis as ha  # noqa: E402

HC = STUDIES / "heathcote_validation"
HC_SETS = ["smoke"] if SMOKE else ["fig3_kg182", "fig4_kg_sweep", "resolution"]
# the study analysis writes its own tables; keep them out of the study folder when called from here
ha.TAB = Path(tempfile.mkdtemp(prefix="paper_hc_"))


def table5_heathcote() -> Path | None:
    spec = yload(HC / "cases.yaml")
    b = {g: yload(HC / "baseline" / f"{g}_params.yaml") for g in ("solid", "fluid", "coupling")}
    cases = {c["notes"]["plate"]: c for c in spec.get("sets", {}).get("fig3_kg182", {}).get("cases", [])}
    if not cases or not b["fluid"]:
        return None
    U, rho, nu_f = float(b["fluid"]["vinf"]), float(b["fluid"]["rho"]), float(b["fluid"]["nu"])
    chord, span = float(b["solid"]["root_chord"]), float(b["solid"]["span"])
    fx, ix = cases["flexible"], cases["inflexible"]
    n = fx["notes"]
    cyc = float(fx["coupling"]["total_time"]) / float(n["period_s"])
    ks = sorted({c["notes"]["kG"] for c in spec["sets"].get("fig4_kg_sweep", {}).get("cases", [])})
    hx = float(fx["solid"]["thickness_ratio"]) * chord * 1e3
    hi = float(ix["solid"]["thickness_ratio"]) * chord * 1e3
    rows = [
        ["$Re$", f"{U * chord / nu_f:,.0f}".replace(",", r"\,"), r"$\nu_s$", f"{fx['solid']['nu']:g}"],
        [r"$E$ (flexible / inflexible)", sci(float(fx["solid"]["E"]), 2) + " / " + sci(float(ix["solid"]["E"]), 2) + " Pa",
         "span", f"{span:.2f} m"],
        [r"$h$ (flexible / inflexible)", f"{hx:.2f} / {hi:.2f} mm", "chord", f"{chord:.2f} m"],
        [r"$\rho_s$ (flexible / inflexible)", f"{fx['solid']['rho_s']:.0f} / {ix['solid']['rho_s']:.0f} kg/m$^3$",
         r"$\rho_f$", f"{rho:g} kg/m$^3$"],
        [r"$U_\infty$", f"{U:.2f} m/s", r"$a_\mathrm{root}/c$", f"{float(fx['solid']['root_heave_amplitude']) / chord:.3f}"],
        ["$k_G$", f"{n['kG']:g} (sweep {min(ks):g}--{max(ks):g})" if ks else f"{n['kG']:g}", r"$\Delta t$",
         f"{n['dt']:g} s"],
        [r"$T_\mathrm{ramp}$", f"{n['ramp_periods']:g}$T$", r"cycles simulated ($k_G=1.82$)",
         f"{cyc:.0f} (fit over {n['fit_periods']:g})"],
        ["rVPM relaxation", str(b["fluid"].get("vpm_relaxation", "")), r"generalized-$\alpha$ $\rho_\infty$",
         f"{float(b['solid'].get('alpha_inf', 0.9)):g}"],
    ]
    return write_tex("table5_heathcote", "llll", ["Symbol", "Value", "Symbol", "Value"], rows,
                     r"Parameters for the validation against Heathcote et al. (2008).", "tab:val_table")


p = table5_heathcote()
done("Table 5 (Heathcote parameters)", p, "" if p else "heathcote cases.yaml missing")

hc_results = ha.collect(HC / "results", HC_SETS) if (HC / "results").is_dir() else []
hc_exp = ha.load_experiment()
hc_gci = ha.resolution_gci(hc_results)
if any(r.set_name in HC_SETS and abs(r["kG"] - 1.82) < 1e-6 and "R" in r.info for r in hc_results):
    done("Fig. 3 (Heathcote tip history, kG 1.82)", ha.fig3(hc_results, hc_exp, hc_gci, outdir=FIG,
                                                            fname="fig3_heathcote_tip_history"))
else:
    skip("Fig. 3 (Heathcote tip history, kG 1.82)", "fig3_heathcote_tip_history", FIG,
         "no completed fig3_kg182 case (fluid-stability candidate first, README)")
if sum(1 for r in hc_results if "R" in r.info) >= 3:
    done("Fig. 4 (Heathcote a_tip/a_root vs kG)", ha.fig4(hc_results, hc_exp, outdir=FIG,
                                                          fname="fig4_heathcote_amplitude_ratio"))
else:
    skip("Fig. 4 (Heathcote a_tip/a_root vs kG)", "fig4_heathcote_amplitude_ratio", FIG,
         "fewer than 3 fitted cases (run fig4_kg_sweep)")
if sum(1 for r in hc_results if "R" in r.info) >= 3:
    done("Fig. 4b (Heathcote phase lag vs kG, cf. Heathcote Fig. 5b)",
         ha.fig_phase(hc_results, hc_exp, outdir=FIG, fname="fig4b_heathcote_phase_lag"))
else:
    skip("Fig. 4b (Heathcote phase lag vs kG, cf. Heathcote Fig. 5b)", "fig4b_heathcote_phase_lag", FIG,
         "fewer than 3 fitted cases (run fig4_kg_sweep)")
# The ramp-independence, wake-sphere and stability sets were dropped from the validation (only the
# resolution check is kept, heathcote_validation/README.md).


def table5b_heathcote_results() -> Path | None:
    """R and phase lag vs experiment with the GCI uncertainty of the resolution set (kG 1.82, flexible)."""
    df = ha.validation_table(hc_results, hc_exp)
    if df.empty:
        return None
    U = {}
    if hc_gci is not None:
        U = {q: hc_gci[q]["U_abs"] for q in ("R", "lag_deg")}
    rows, groups = [], {}
    for plate in ("flexible", "inflexible"):
        sub = df[df["plate"] == plate].sort_values("kG")
        if sub.empty:
            continue
        groups[len(rows)] = f"{plate} plate"
        for r in sub.itertuples():
            gci_here = plate == "flexible" and abs(r.kG - 1.82) < 1e-6 and U
            pm = (lambda q, v, d: f"{v:.{d}f} $\\pm$ {U[q]:.{d}f}" if gci_here else f"{v:.{d}f}")
            rows.append([f"{r.kG:.2f}", pm("R", r.R_sim, 3), f"{r.R_exp:.3f}" if np.isfinite(r.R_exp) else "--",
                         f"{r.R_err_pct:+.1f}" if np.isfinite(r.R_err_pct) else "--",
                         pm("lag_deg", r.lag_sim_deg, 1), f"{r.lag_exp_deg:.1f}" if np.isfinite(r.lag_exp_deg) else "--",
                         f"{r.lag_err_deg:+.1f}" if np.isfinite(r.lag_err_deg) else "--"])
    df.to_csv(TAB / "table5b_heathcote_results.csv", index=False)
    cap = (r"Tip/root amplitude ratio $R=a_\mathrm{tip}/a_\mathrm{root}$ and tip phase lag $\phi$ (tip after root), "
           r"VarFlExI vs Heathcote et al. (2008). Experiment at $k_G=1.82$: harmonic fit of their Fig.~4 (root "
           r"top-dead-centre at $t/T=0$); elsewhere linear interpolation of their Fig.~5(a,b). $\pm$: GCI$_\mathrm{fine}$ "
           r"uncertainty of the resolution study ($N_\mathrm{span}$ and plate mesh refined together at fixed $\Delta t$, $r=2$).")
    if (df["set"] == "smoke").any():
        cap = "SMOKE TEST, NOT A RESULT. " + cap
    return write_tex("table5b_heathcote_results", "lcccccc",
                     ["$k_G$", r"$R_\mathrm{sim}$", r"$R_\mathrm{exp}$", r"$\Delta R$ [\%]", r"$\phi_\mathrm{sim}$ [deg]",
                      r"$\phi_\mathrm{exp}$ [deg]", r"$\Delta\phi$ [deg]"], rows, cap, "tab:heathcote_results",
                     groups=groups)


def table5c_heathcote_numerics() -> Path | None:
    """Numerical checks at kG 1.82: GCI, ramp, removal sphere, repeat, and the fluid-stability fix."""
    rows, out = [], []
    if hc_gci is not None:
        for q, lab in (("R", "$R$"), ("lag_deg", r"$\phi$")):
            g = hc_gci[q]
            rows.append([f"resolution (GCI$_\\mathrm{{fine}}$), {lab}", f"{g['f1']:.4g}", f"{g['f_ext']:.4g}",
                         f"{100 * g['gci_fine']:.2f} \\%", f"$p={g['p']:.2f}$" + (" (formal)" if g["p_used_formal"] else "")])
            out.append({"check": f"gci_{q}", "value": g["f1"], "reference": g["f_ext"], "change": 100 * g["gci_fine"]})
    sens = ha.sensitivity_table(hc_results)
    for r in sens.itertuples():
        rows.append([r.check, f"$R={r.R:.3f}$, $\\phi={r.lag_deg:.1f}$", f"$R={r.R_ref:.3f}$, $\\phi={r.lag_ref_deg:.1f}$",
                     f"{r.dR_pct:+.2f} \\% / {r.dlag_deg:+.2f} deg", ""])
        out.append({"check": r.check, "value": r.R, "reference": r.R_ref, "change": r.dR_pct, "dlag_deg": r.dlag_deg})
    if not SMOKE:
        st = ha.stability_table(HC / "results")
        if not st.empty:
            for (set_name, cand), g in st.groupby(["set", "candidate"], sort=False):
                if "inner" not in cand and set_name != "stability_confirm":
                    continue
                rows.append([f"fluid stability: {cand.replace('_', ' ')} ({set_name.replace('_', ' ')})",
                             f"{int(g['passed_run'].sum())}/{len(g)} repeats stable",
                             f"$t_\\mathrm{{end}}/T \\geq {g['t_end_over_T'].min():.2f}$",
                             f"max $|L|$ {g['max_abs_lift_N'].max():.2g} N",
                             f"{g['inner_mean_sweeps'].mean():.1f} sweeps" if np.isfinite(g['inner_mean_sweeps'].mean()) else ""])
                out.append({"check": f"stability_{cand}", "value": float(g["passed_run"].sum()), "reference": float(len(g))})
    if not rows:
        return None
    pd.DataFrame(out).to_csv(TAB / "table5c_heathcote_numerics.csv", index=False)
    cap = (r"Numerical checks of the validation at $k_G=1.82$ (flexible plate): discretisation uncertainty "
           r"(GCI$_\mathrm{fine}$, $N_\mathrm{span}$ and plate mesh refined together, $r=2$)"
           + (", sensitivity cases" if len(sens) else "") + ".")
    if SMOKE:
        cap = "SMOKE TEST, NOT A RESULT. " + cap
    return write_tex("table5c_heathcote_numerics", "lllll", ["Check", "Value", "Reference", "Change", "Note"], rows, cap,
                     "tab:heathcote_numerics", wide=True)


for item, stem, fn in (("Table 5b (Heathcote R and phase vs experiment)", "table5b_heathcote_results", table5b_heathcote_results),
                       ("Table 5c (Heathcote numerical checks)", "table5c_heathcote_numerics", table5c_heathcote_numerics)):
    p = fn()
    if p is None:
        skip(item, stem, TAB, "no fitted Heathcote cases (run ./run.sh paper in heathcote_validation)")
    else:
        done(item, p)
shutil.rmtree(ha.TAB, ignore_errors=True)

# %% [markdown]
# ## Table 6 and time-complexity figure (`studies/time_complexity`)
#
# Mean wall time per coupled step over the repeats (95 % t-interval), split into fluid,
# solid and transfer; the figure shows (a) the component costs of the Table 6 cases and
# (b) the per-step fluid cost against the particle count (particle_growth run).

# %%
TC = STUDIES / "time_complexity" / "results"
TC_SET = "smoke" if SMOKE else "paper_table6"
TC_COMP = {"fluid": ["fluid_advance", "fluid_callback"], "solid": ["solid_solve", "solid_io", "solid_post"],
           "transfer": ["force_transfer", "geometry_transfer"], "coupler": ["coupler_other"]}
TC_LAB = {"fluid": "fluid (VLM + rVPM)", "solid": "structure (Newton + output)", "transfer": "load + geometry transfer",
          "coupler": "coupler / sockets"}
TC_CASES = [("baseline", r"$\Delta t$", "0.001 s (baseline)"), ("dt_0.010", r"$\Delta t$", "0.010 s"),
            ("dt_0.050", r"$\Delta t$", "0.050 s"), ("nspan_20", r"$N_\mathrm{span}$", "20"),
            ("nspan_110", r"$N_\mathrm{span}$", "110"), ("nspan_200", r"$N_\mathrm{span}$", "200"),
            ("pps_2", r"$N_p^{(k)}-N_p^{(k-1)}$", "2"), ("pps_3", r"$N_p^{(k)}-N_p^{(k-1)}$", "3")]


def tc_summary(set_name: str) -> pd.DataFrame | None:
    f = TC / set_name / "benchmark_runs.csv"
    if not f.exists():
        return None
    from scipy import stats
    runs = pd.read_csv(f)
    out = []
    for case, g in runs.groupby("case", sort=False):
        rec = {"case": case, "n": len(g), "n_particles_final": g["n_particles_final"].mean(),
               "n_structural_dof": g["n_structural_dof"].iloc[0]}
        def m_ci(col):
            v = g[col].dropna().to_numpy(float)
            ci = stats.t.ppf(0.975, v.size - 1) * v.std(ddof=1) / math.sqrt(v.size) if v.size > 1 else float("nan")
            return (v.mean() if v.size else float("nan")), ci
        rec["step"], rec["step_ci"] = m_ci("mean_step_s")
        for k, cols in TC_COMP.items():
            rec[k] = sum(g[f"mean_{c}_step_s"].fillna(0).mean() for c in cols)
        out.append(rec)
    return pd.DataFrame(out)


def table6_tc(s: pd.DataFrame) -> Path:
    s.to_csv(TAB / "table6_time_complexity.csv", index=False)
    rows, groups = [], {}
    order = TC_CASES if not SMOKE else [(c, "case", c.replace("_", r"\_")) for c in s["case"]]
    for case, sym, val in order:
        r = s[s["case"] == case]
        if r.empty:
            continue
        r = r.iloc[0]
        tot = r["step"]
        rows.append([sym, val, f"{tot:.3f} $\\pm$ {r['step_ci']:.3f}" if np.isfinite(r["step_ci"]) else f"{tot:.3f}",
                     *[f"{100 * r[k] / tot:.0f}" for k in ("fluid", "solid", "transfer")],
                     f"{r['n_particles_final']:.0f}"])
    return write_tex("table6_time_complexity", "llcrrrr",
                     ["Parameter", "Value", r"$t_\mathrm{step}$ [s]", r"fluid [\%]", r"structure [\%]",
                      r"transfer [\%]", "$N_p$ (end)"], rows,
                     r"Measured wall time per coupled step (mean over repeats $\pm$ 95\,\% confidence interval, "
                     r"single thread, after warm-up) on the Table~3 baseline, varying one parameter at a time, and its "
                     r"split between the fluid solver, the structural solver and the interface transfer.",
                     "tab:time_complexity", wide=True)


def fig_tc(s: pd.DataFrame) -> Path:
    growth = TC / ("smoke" if SMOKE else "particle_growth") / "benchmark_runs.csv"
    fig, axes = plt.subplots(1, 2, figsize=(vp.DOUBLE_COLUMN, 0.36 * vp.DOUBLE_COLUMN),
                             gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    order = [c for c, *_ in TC_CASES if c in set(s["case"])] if not SMOKE else list(s["case"])
    labels = {c: v for c, _, v in TC_CASES}
    sub = s.set_index("case").loc[order]
    x = np.arange(len(sub))
    bottom = np.zeros(len(sub))
    for i, k in enumerate(TC_COMP):
        v = sub[k].to_numpy(float)
        ax.bar(x, v, bottom=bottom, width=0.68, color=vp.PALETTE[i], label=TC_LAB[k], edgecolor="white", lw=0.3)
        bottom += v
    ax.errorbar(x, sub["step"], yerr=sub["step_ci"], fmt="none", ecolor="k", capsize=1.8, lw=0.6)
    names = {"baseline": r"$\Delta t$=0.001", "dt_0.010": r"$\Delta t$=0.01", "dt_0.050": r"$\Delta t$=0.05",
             "nspan_20": r"$N_\mathrm{span}$=20", "nspan_110": "110", "nspan_200": "200", "pps_2": r"$p$=2", "pps_3": "3"}
    ax.set_xticks(x)
    ax.set_xticklabels([names.get(c, c.replace("_", " ")) for c in sub.index], rotation=35, ha="right")
    ax.set_ylabel("wall time per coupled step [s]")
    ax.legend(loc="upper left", fontsize=6, ncol=2)
    ax.set_ylim(0, bottom.max() * 1.35)
    ax.text(0.98, 0.96, "(a)", transform=ax.transAxes, ha="right", va="top")
    ax = axes[1]
    pts = []
    if growth.exists():
        for _, r in pd.read_csv(growth).iterrows():
            f = Path(r["run_dir"]) / "results" / "coupling" / "coupling_history.csv"
            if f.exists():
                d = pd.read_csv(f, usecols=["step", "particle_count", "fluid_advance_between_callbacks_time"])
                d = d[(d["step"] > r["n_warm"]) & (d["step"] < d["step"].max())].dropna()
                pts.append(d)
    if pts:
        d = pd.concat(pts)
        d = d[(d["particle_count"] > 0) & (d["fluid_advance_between_callbacks_time"] > 0)]
        N, t = d["particle_count"].to_numpy(float), d["fluid_advance_between_callbacks_time"].to_numpy(float)
        ax.loglog(N, t, ".", ms=1.2, color=vp.PALETTE[0], alpha=0.35, rasterized=True, label="per step")
        edges = np.geomspace(N.min(), N.max() * 1.0001, 21)
        idx = np.digitize(N, edges)
        b = pd.DataFrame({"N": N, "t": t, "b": idx}).groupby("b").agg(N=("N", "median"), t=("t", "median"),
                                                                       k=("t", "size"))
        b = b[b["k"] >= 3]
        if len(b) >= 3:
            ax.loglog(b["N"], b["t"], "o", color="k", ms=2.6, mfc="white", label="binned median")
            up = b[b["N"] >= np.sqrt(b["N"].min() * b["N"].max())]
            if len(up) >= 2:
                pfit, a0 = np.polyfit(np.log(up["N"]), np.log(up["t"]), 1)
                Ns = np.geomspace(up["N"].min(), up["N"].max(), 20)
                ax.loglog(Ns, np.exp(a0) * Ns ** pfit, color=vp.PALETTE[1], lw=1.1, label=f"fit $N_p^{{{pfit:.2f}}}$")
            Nm, tm = b["N"].iloc[len(b) // 2], b["t"].iloc[len(b) // 2]
            Ns = np.geomspace(b["N"].min(), b["N"].max(), 40)
            ax.loglog(Ns, tm * Ns * np.log(Ns) / (Nm * np.log(Nm)), "--", color="0.4", lw=0.7, label=r"$N_p\log N_p$")
            ax.loglog(Ns, tm * (Ns / Nm) ** 2, ":", color="0.4", lw=0.8, label=r"$N_p^2$")
            ax.set_ylim(b["t"].min() / 3, b["t"].max() * 3)
        ax.legend(loc="upper left", fontsize=6)
    else:
        ax.text(0.5, 0.5, "particle_growth\nnot run", transform=ax.transAxes, ha="center", va="center", color="0.4")
    ax.set_xlabel("particles $N_p$")
    ax.set_ylabel("fluid advance per step [s]")
    ax.text(0.98, 0.04, "(b)", transform=ax.transAxes, ha="right", va="bottom")
    fig.tight_layout(w_pad=1.5)
    return save(fig, "fig_time_complexity")


tcs = tc_summary(TC_SET)
if tcs is None or tcs.empty:
    skip("Table 6 (time complexity)", "table6_time_complexity", TAB, f"time_complexity set {TC_SET} not run")
    skip("Fig. time complexity", "fig_time_complexity", FIG, f"time_complexity set {TC_SET} not run")
else:
    done("Table 6 (time complexity)", table6_tc(tcs))
    done("Fig. time complexity", fig_tc(tcs))

TC_LABELS = {"fluid_advance": "fluid advance (VLM + rVPM/FMM)", "fluid_callback": "force extraction",
             "solid_solve": "solid Newton solve", "force_transfer": r"force transfer F$\to$S",
             "geometry_transfer": r"geometry transfer S$\to$F", "solid_io": "solid output",
             "solid_post": "solid post-processing", "coupler_other": "coupler / sockets", "step": "total step"}
TC_SIZE = {"n_span": r"$N_\mathrm{span}$", "n_structural_dof": "structural DOF",
           "particles_per_step": "particles shed per step $p$"}


def table6b_exponents() -> Path | None:
    """Cost exponents t ~ x^p from the scaling sets (time_complexity analysis, tc_fits.csv) and the
    per-step particle-count growth fit (tc_particle_growth_fit.csv); smoke rows only in --smoke mode."""
    d = STUDIES / "time_complexity" / "tables"
    fits = pd.read_csv(d / "tc_fits.csv") if (d / "tc_fits.csv").exists() else pd.DataFrame()
    grow = pd.read_csv(d / "tc_particle_growth_fit.csv") if (d / "tc_particle_growth_fit.csv").exists() else pd.DataFrame()
    keep = (lambda v: v == "smoke") if SMOKE else (lambda v: v != "smoke")
    fits = fits[fits["set"].map(keep)] if not fits.empty else fits
    grow = grow[grow["source"].map(keep)] if not grow.empty else grow
    if fits.empty and grow.empty:
        return None
    pm = lambda p, ci: "--" if not np.isfinite(p) else (f"${p:.2f}\\pm{ci:.2f}$" if np.isfinite(ci) else f"${p:.2f}$")  # noqa: E731
    rows, out = [], []
    for f in fits.itertuples():
        if f.component not in ("fluid_advance", "solid_solve", "force_transfer", "geometry_transfer", "step"):
            continue
        rows.append([f.set.replace("_", r"\_"), TC_SIZE.get(f.x, f.x), TC_LABELS.get(f.component, f.component),
                     f"{f.x_min:.4g}--{f.x_max:.4g}", pm(f.p, f.ci), f"{f.r2:.3f}", f"{int(f.n)}"])
        out.append(f._asdict())
    for g in grow.itertuples():
        for tag, name in (("all", "all bins"), ("upper", "upper half")):
            pv = getattr(g, f"{tag}_p", np.nan)
            if np.isfinite(pv):
                rows.append([g.source.replace("_", r"\_"), "$N_p$ (per step)", f"{TC_LABELS.get(g.component, g.component)} ({name})",
                             f"{getattr(g, f'{tag}_x_min'):.3g}--{getattr(g, f'{tag}_x_max'):.3g}",
                             pm(pv, getattr(g, f"{tag}_ci")), f"{getattr(g, f'{tag}_r2'):.3f}", f"{int(getattr(g, f'{tag}_n'))}"])
                out.append({"set": g.source, "x": "particle_count", "component": f"{g.component}_{tag}", "p": pv,
                            "ci": getattr(g, f"{tag}_ci"), "r2": getattr(g, f"{tag}_r2")})
    if not rows:
        return None
    pd.DataFrame(out).to_csv(TAB / "table6b_tc_exponents.csv", index=False)
    cap = (r"Empirical cost exponents $t\propto x^p$ of one coupled step and its components (least squares in "
           r"log-log over all repeats, 95\,\% t-interval; single thread). Valid over the sampled range only.")
    if SMOKE:
        cap = "SMOKE TEST, NOT A RESULT. " + cap
    return write_tex("table6b_tc_exponents", "lllcccc", ["Set", "Size", "Component", "Range", "Exponent $p$", "$R^2$",
                                                        "Runs"], rows, cap, "tab:tc_exponents", wide=True)


p = table6b_exponents()
if p is None:
    skip("Table 6b (cost exponents)", "table6b_tc_exponents", TAB,
         "scaling sets not run/analysed (time_complexity ./run.sh paper; --analyse-only)")
else:
    done("Table 6b (cost exponents)", p)

# %% [markdown]
# ## MMS: Table 7 (observed orders), Fig. 5, Table 9 (reconstruction), Table 11 (parameters)

# %%
from fig5_plot import ls_order, plot_fig5, plot_fig5_finite  # noqa: E402

MMS_CFG = yload(STUDIES / "mms" / "mms_config.yaml")
MMS_RES = ROOT / MMS_CFG.get("output_dir", "studies/mms/results")


def _rd(rel: str) -> pd.DataFrame | None:
    f = MMS_RES / rel
    return pd.read_csv(f) if f.exists() else None


def _coupled(variant: str) -> pd.DataFrame | None:
    recs = []
    for d in sorted((MMS_RES / "coupled" / variant).glob("level_*"), key=lambda p: int(p.name.split("_")[1])):
        f = d / "case_errors.json"
        if f.exists():
            e = json.loads(f.read_text())
            recs.append({"r": e["level"]["r"], **e["final"]})
    return pd.DataFrame(recs) if recs else None


def _o(df, x, col) -> str:
    if df is None or col not in df or len(df) < 2:
        return "--"
    xv, ev = df[x].to_numpy(float), df[col].to_numpy(float)
    ordr = np.argsort(-xv)
    if np.any(np.diff(ev[ordr]) > 0):
        return f"non-monotone (fit {ls_order(xv, ev):.2f})"
    return f"{ls_order(xv, ev):.2f}"


def table7_mms() -> Path | None:
    sp, tm, sc = _rd("structural/structural_spatial.csv"), _rd("structural/structural_temporal_production_alpha.csv"), \
        _rd("structural/scalar_genalpha_production.csv")
    if sp is None and tm is None:
        return None
    F = {m: _rd(f"transfer/transfer_force_{m}.csv") for m in ("crm", "mc_crm", "line_mccrm", "rbf", "rbf_p2")}
    D = {m: _rd(f"transfer/transfer_displacement_{m}.csv") for m in ("crm", "rbf", "trace", "rbf_p2")}
    vs, vt = _rd("vpm/vpm_spatial.csv"), _rd("vpm/vpm_temporal_selfconvergence.csv")
    tw, pr, ng = _coupled("two_way"), _coupled("prescribed_structure"), _coupled("bc_without_surface_velocity")
    for df in (tw, pr, ng):
        if df is not None:
            df["x"] = 1.0 / df["r"]
    lv = lambda df: f"$r={','.join(str(int(r)) for r in df['r'])}$" if df is not None else ""  # noqa: E731
    rows = [
        ["Structural", rf"Generalized-$\alpha$ scalar test: {_o(sc, 'dt', 'rel_err')}; plate spatial $L^2$ "
         rf"($u_0$, $w$, $\theta_y$): {_o(sp, 'h_span', 'e_u')}, {_o(sp, 'h_span', 'e_w')}, {_o(sp, 'h_span', 'e_theta_y')}; "
         rf"plate spatial $H^1$ ($w$, $\boldsymbol\theta$): {_o(sp, 'h_span', 'e_w_h1')}, {_o(sp, 'h_span', 'e_theta_h1')}; "
         rf"plate temporal ($u_0$, $w$, $\theta_y$): {_o(tm, 'dt', 'e_u')}, {_o(tm, 'dt', 'e_w')}, {_o(tm, 'dt', 'e_theta_y')}"],
        ["Interface transfer", rf"Force transfer, plate response $e_w$ (CRM, MC-CRM, MC-CRM$_\ell$, RBF, RBF on the "
         rf"P2 trace): {_o(F['crm'], 'h_panel', 'e_response_w')}, {_o(F['mc_crm'], 'h_panel', 'e_response_w')}, "
         rf"{_o(F['line_mccrm'], 'h_panel', 'e_response_w')}, {_o(F['rbf'], 'h_panel', 'e_response_w')}, "
         rf"{_o(F['rbf_p2'], 'h_panel', 'e_response_w')}; "
         rf"displacement, leading edge (CRM, RBF, P2 trace, RBF on the P2 trace): {_o(D['crm'], 'h_panel', 'e_le')}, "
         rf"{_o(D['rbf'], 'h_panel', 'e_le')}, {_o(D['trace'], 'h_panel', 'e_le')}, {_o(D['rbf_p2'], 'h_panel', 'e_le')}"],
        ["Free-space rVPM", rf"Spatial ($u$, $\omega$): {_o(vs, 'h', 'e_u')}, {_o(vs, 'h', 'e_omega')}; temporal "
         rf"self-convergence: {_o(vt, 'dt', 'self_diff_u')}, {_o(vt, 'dt', 'self_diff_omega')}"],
        [f"Coupled, two-way ({lv(tw)})", rf"Circulation, panel force, control-point geometry, edge geometry: "
         rf"{_o(tw, 'x', 'e_gamma')}, {_o(tw, 'x', 'e_force')}, {_o(tw, 'x', 'e_cp_geometry')}, "
         rf"{_o(tw, 'x', 'e_edge_geometry')}; plate ($w$, $\theta_y$, $u_0$): {_o(tw, 'x', 'solid_e_w')}, "
         rf"{_o(tw, 'x', 'solid_e_theta_y')}, {_o(tw, 'x', 'solid_e_u')}; particle fields (control-point velocity, "
         rf"grid velocity, grid vorticity): {_o(tw, 'x', 'e_vvpm_cp')}, {_o(tw, 'x', 'e_grid_u_ring')}, "
         rf"{_o(tw, 'x', 'e_grid_omega')}"],
        ["Control cases", rf"Prescribed-structure circulation: {_o(pr, 'x', 'e_gamma')}; surface velocity omitted: "
         rf"{_o(ng, 'x', 'e_gamma')}"],
    ]
    # Finite rotations (rotation_model finite, geometrically exact director plate)
    spf = _rd("structural/structural_spatial_finite.csv")
    tmf = _rd("structural/structural_temporal_finite_production_alpha_selfconvergence.csv")
    twf = _coupled("two_way_finite")
    if twf is not None:
        twf["x"] = 1.0 / twf["r"]
    if spf is not None or tmf is not None:
        rot = ""
        if spf is not None and "max_rotation_rad" in spf:
            rot = f" (rotations up to {float(spf['max_rotation_rad'].max()):.2f} rad)"
        rows.append(["Structural, finite rotations",
                     rf"Plate spatial $L^2$ ($u_0$, $w$, $\theta_x$, $\theta_y$){rot}: {_o(spf, 'h_span', 'e_u')}, "
                     rf"{_o(spf, 'h_span', 'e_w')}, {_o(spf, 'h_span', 'e_theta_x')}, {_o(spf, 'h_span', 'e_theta_y')}; "
                     rf"$H^1$ ($w$, $\boldsymbol\theta$): {_o(spf, 'h_span', 'e_w_h1')}, {_o(spf, 'h_span', 'e_theta_h1')}; "
                     rf"temporal, successive-$\Delta t$ differences ($u_0$, $w$, $\theta_x$, $\theta_y$): "
                     rf"{_o(tmf, 'dt', 'd_u')}, {_o(tmf, 'dt', 'd_w')}, {_o(tmf, 'dt', 'd_theta_x')}, {_o(tmf, 'dt', 'd_theta_y')}"])
    if twf is not None:
        rows.append([f"Coupled, two-way, finite rotations ({lv(twf)})",
                     rf"Circulation, panel force: {_o(twf, 'x', 'e_gamma')}, {_o(twf, 'x', 'e_force')}; "
                     rf"plate ($w$, $\theta_x$, $\theta_y$, $u_0$): {_o(twf, 'x', 'solid_e_w')}, {_o(twf, 'x', 'solid_e_theta_x')}, "
                     rf"{_o(twf, 'x', 'solid_e_theta_y')}, {_o(twf, 'x', 'solid_e_u')}"])
    p = TAB / "table7_mms_orders.tex"
    lines = ["\\begin{table*}[t]", "\\centering",
             "\\caption{Least-squares observed orders in the MMS studies (all refinement levels).}",
             "\\label{tab:mms_orders}", "\\begin{tabularx}{\\textwidth}{lX}", "\\toprule",
             "Study & Observed orders \\\\", "\\midrule", *[f"{a} & {b} \\\\" for a, b in rows],
             "\\bottomrule", "\\end{tabularx}", "\\end{table*}", ""]
    p.write_text("\n".join(lines))
    return p


p = table7_mms()
done("Table 7 (MMS observed orders)", p, "" if p else "run studies/mms ./run.sh all")
paths = plot_fig5(MMS_RES, FIG) if MMS_RES.is_dir() else []
if paths:
    done("Fig. 5 (MMS convergence)", paths[0])
else:
    skip("Fig. 5 (MMS convergence)", "fig5_mms", FIG, "no MMS results")
paths = plot_fig5_finite(MMS_RES, FIG) if MMS_RES.is_dir() else []
if paths:
    done("Fig. 5b (MMS, finite rotations)", paths[0])
else:
    skip("Fig. 5b (MMS, finite rotations)", "fig5b_mms_finite", FIG,
         "run studies/mms ./run.sh finite (structural finite parts + coupled two_way_finite)")


def table9_reconstruction() -> Path | None:
    """Eulerian reconstruction settings per coupled two-way level (paper Appendix Table 9)."""
    g = MMS_CFG.get("coupled", {}).get("grid", {})
    lv = []
    for d in sorted((MMS_RES / "coupled" / "two_way").glob("level_*"), key=lambda p: int(p.name.split("_")[1])):
        f = d / "fluid_mms_history.jsonl"
        if not f.exists():
            continue
        smin, nmax, ndyn = np.inf, 0, 0
        for line in f.read_text().splitlines():
            pp = json.loads(line).get("particles", {})
            smin = min(smin, pp.get("sigma_min", np.inf))
            nmax = max(nmax, pp.get("particle_count", 0))
            ndyn = max(ndyn, pp.get("dynamic_count", 0))
        lv.append({"r": int(d.name.split("_")[1]), "sigma_min": smin, "particles": nmax, "free": ndyn,
                   "bound": nmax - ndyn})
    if not lv or not g:
        return None
    bnd, nod = np.asarray(g["bounds"], float), np.asarray(g["nodes"], int)
    hr = float(np.max((bnd[:, 1] - bnd[:, 0]) / (nod - 1)))
    df = pd.DataFrame(lv)
    df["h_r"] = hr
    df["h_r_over_sigma_min"] = hr / df["sigma_min"]
    df.to_csv(TAB / "table9_reconstruction.csv", index=False)
    head = ["Quantity"] + [f"$r={r}$" for r in df["r"]]
    rows = [[r"$N_x^r\times N_y^r\times N_z^r$"] + [r"$\times$".join(map(str, nod))] * len(df),
            [r"$h_r$ (m)"] + [f"{hr:.4f}"] * len(df),
            [r"$\sigma_\mathrm{min}$ (m)"] + [f"{v:.4f}" for v in df["sigma_min"]],
            [r"$h_r/\sigma_\mathrm{min}$"] + [f"{v:.2f}" for v in df["h_r_over_sigma_min"]],
            ["Free particles"] + [f"{v:d}" for v in df["free"]],
            ["Bound particles"] + [f"{v:d}" for v in df["bound"]],
            ["Total particles reconstructed"] + [f"{v:d}" for v in df["particles"]]]
    return write_tex("table9_reconstruction", "l" + "c" * len(df), head, rows,
                     "Eulerian reconstruction settings of the coupled MMS at each refinement level (fixed box "
                     f"$[{bnd[0, 0]:g},{bnd[0, 1]:g}]\\times[{bnd[1, 0]:g},{bnd[1, 1]:g}]\\times[{bnd[2, 0]:g},{bnd[2, 1]:g}]$ m; "
                     "particle counts are the maxima over the run).", "tab:mms_reconstruction")


p = table9_reconstruction()
done("Table 9 (Eulerian reconstruction)", p, "" if p else "no coupled MMS levels")
_forget("table10_reconstruction_grid", TAB)
done("Table 10 (reconstruction grid refinement)", None,
     "no data: the MMS does not save particle states, so the finer-grid check needs a new MMS hook (see RESULTS_STATUS.md)")


def table11_mms_params() -> Path | None:
    t = MMS_CFG.get("target") or {}
    fl = MMS_CFG.get("fluid", {})
    st, ci, rg = t.get("structure", {}), t.get("circulation", {}), t.get("ring", {})
    sp_shape = MMS_CFG.get("structural", {}).get("spatial", {}).get("target_shape", st.get("shape"))
    if not st:
        return None
    s = BASE["solid"]
    mo = rg.get("moment_amplitude", [np.nan] * 3)
    ph = rg.get("moment_phase", [np.nan] * 3)
    rows = [
        [r"$\omega_q$, $\theta_0$", f"{st.get('omega'):g} rad s$^{{-1}}$, {st.get('theta0'):g} rad",
         r"$\Gamma_0$", f"{ci.get('G0'):g} m$^2$ s$^{{-1}}$"],
        [r"$a_u$, $\epsilon_s$", f"{sci(st.get('a_u'))}, {sci(st.get('eps_shear'))} rad",
         r"$a_\Gamma$, $\beta_\Gamma$, $\phi_\Gamma$", f"{ci.get('a'):g}, {ci.get('beta'):g}, {ci.get('phase'):g}"],
        [r"$\varphi_0$, $R$", f"{rg.get('rho0'):g}, {rg.get('radius'):g} m", r"$\omega_\Gamma$",
         f"{ci.get('omega'):g} rad s$^{{-1}}$"],
        [r"$\mathbf x_{c,0}$", "(" + ", ".join(f"{v:g}" for v in rg.get("center0", [])) + ") m",
         r"$U_\infty$, $\alpha$, $\rho_f$", f"{fl.get('vinf'):g} m s$^{{-1}}$, {fl.get('aoa_deg'):g}$^\\circ$, "
         f"{fl.get('rho'):g} kg m$^{{-3}}$"],
        [r"$(m_1,m_2,m_3)$", "(" + ", ".join(f"{v:g}" for v in mo) + ")", r"$\sigma_\mathrm{surf}$",
         f"{fl.get('sigma_surface'):g}\\,$b$"],
        [r"$\omega_m$, $(\phi_1,\phi_2)$", f"{rg.get('moment_omega'):g} rad s$^{{-1}}$, ({ph[0]:g}, {ph[1]:g})",
         r"$\alpha_m$, $\alpha_f$", f"{float(s['alpha_m']):.4f}, {float(s['alpha_f']):.4f}"],
    ]
    note = ""
    if sp_shape == "twist_cosine":
        note = (r" The plate spatial study uses $\Theta(y)=\theta_0[1-\cos(\pi y/2b)]$ (in $\hat w$ and $\hat u_0$) so "
                r"that the target is not exactly representable by P2; the coupled study uses $\Theta(y)=\theta_0(y/b)^2$; "
                r"the temporal study uses a P2-exact bending field $\hat w=\theta_0 b(y/b)^2$.")
    fin = MMS_CFG.get("structural", {}).get("finite")
    fcv = MMS_CFG.get("coupled", {}).get("variant_overrides", {}).get("two_way_finite", {}).get("structure")
    if fin:
        fs, ft = {**fin.get("structure", {}), **fin["spatial"].get("structure", {})}, \
            {**st, **fin.get("structure", {}), **fin["temporal"].get("structure", {})}
        note += (r" Finite-rotation MMS (geometrically exact director plate): chord sections rotate rigidly by "
                 r"$\phi=\theta_0 Z(y/b)S(t)$ about $x_{bv}$, $\hat u_0=(x-x_{bv})(\cos\phi-1)+a_u(x-x_{bv})ZS$, "
                 r"$\hat w=-(x-x_{bv})\sin\phi$, and $\boldsymbol\theta$ places the director on the normal of the "
                 r"deformed surface plus $\epsilon_s\boldsymbol\psi S$; "
                 f"spatial: $\\theta_0$ = {fs.get('theta0'):g} rad, $a_u$ = {sci(fs.get('a_u'))}, "
                 f"$\\epsilon_s$ = {sci(fs.get('eps_shear'))} rad, at $S=2$; temporal: $\\omega_q$ = {ft.get('omega'):g} "
                 r"rad s$^{-1}$ without Rayleigh damping, so that the rotary inertia enters the source")
        if fcv:
            note += f"; coupled: $\\theta_0$ = {fcv.get('theta0'):g} rad"
        note += "."
    return write_tex("table11_mms_parameters", "llll", ["Parameter", "Value", "Parameter", "Value"], rows,
                     "Parameters of the manufactured solution, Eqs.~(52)--(54)." + note, "tab:mms_parameters")


p = table11_mms_params()
done("Table 11 (MMS parameters)", p, "" if p else "mms_config.yaml has no target block")

# %% [markdown]
# ## Appendix A: convergence with observed order and GCI (`studies/parameter_sweeps`, conv_* sets)
#
# Revision plan P5 / item 23: the former sweeps (paper_dt with the unresolved dt = 0.05 s, U dt/c = 3.3;
# paper_nspan; paper_pps) are replaced by the refinement sets conv_dt (dt, fixed lambda), conv_nspan,
# conv_pps and conv_solid_mesh (r = 2; one quantity refined per set, the others at Table 3), each with
# observed order, Richardson extrapolate and GCI_fine (F_s = 1.25). Table 8 lists the levels, Table A1 the
# GCI, Fig. A1 the error vs h. Table A2 (E study) is skipped unless a physical_stiffness set exists.
# The legacy Figs. 6-9 and Table 8b are drawn only if the paper_* sets exist.
#
# Time and deflection in convective units, t* = t U/c_ref and s* = s_tip/c_ref.

# %%
import sensitivity_analysis as sa  # noqa: E402

PS = STUDIES / "parameter_sweeps"
SPEC = sa.load_spec(PS / "cases.yaml")
SW = {"dt": "paper_dt", "nspan": "paper_nspan", "pps": "paper_pps"}
if SMOKE:
    SW = {k: "smoke" for k in SW}
CONV = ["smoke"] if SMOKE else ["conv_dt", "conv_nspan", "conv_pps", "conv_solid_mesh"]
CONV_TITLE = {"conv_dt": r"$\Delta t$, fixed $\lambda$ ($\sigma\propto\Delta t$)",
              "conv_nspan": r"$N_\mathrm{span}$", "conv_pps": r"particles per step $p$",
              "conv_solid_mesh": "plate mesh", "smoke": "smoke (pipeline test)"}
A_QOIS = ["CL_mean", "CD_mean", "s_mean", "f1_Hz"]


def conv_cases(set_name: str):
    """Every case of a set (missing ones included, for the level list) with its scalars computed."""
    meta = sa.set_meta(SPEC, set_name)
    cases = sa.load_set_cases(SPEC, set_name, PS / "results")
    for c in cases:
        if c.case is not None:
            try:
                sa.build_series(c)
                sa.compute_scalars(c, meta)
            except Exception as exc:  # noqa: BLE001
                print(f"  scalars of {set_name}/{c.name}: {exc}")
    return cases, meta


def sweep(set_name: str):
    meta = sa.set_meta(SPEC, set_name)
    cases = sa.load_set_cases(SPEC, set_name, PS / "results")
    for c in cases:
        sa.build_series(c)
        if c.case is not None:
            try:
                sa.compute_scalars(c, meta)
            except Exception as exc:  # noqa: BLE001
                print(f"  scalars of {c.name}: {exc}")
    cases = [c for c in cases if c.complete and "aero_tstar" in c.series]
    return cases, meta


def _win(meta, cases):
    w = meta.get("mean_window_tstar")
    if w and cases:
        t_end = min(c.series["aero_tstar"].max() for c in cases)
        if t_end >= w[1] * 0.98 or SMOKE:
            return float(w[0]), float(w[1])
    return None


def _colors(cases):
    return {c.name: vp.PALETTE[i % len(vp.PALETTE)] for i, c in enumerate(cases)}


def _ylim_after(ax, cases, key, tmin=1.0):
    v = np.concatenate([c.series[key][c.series["aero_tstar"] >= tmin] for c in cases] or [np.array([])])
    v = v[np.isfinite(v)]
    if v.size:
        lo, hi = np.percentile(v, [0.5, 99.5])
        pad = 0.08 * (hi - lo if hi > lo else abs(hi) + 1e-12)
        ax.set_ylim(lo - pad, hi + pad)


def _time(ax, cases, key, ylabel, win, cols):
    for i, c in enumerate(cases):
        ax.plot(c.series["aero_tstar"], c.series[key], color=cols[c.name], lw=0.9,
                ls=["-", "--", "-.", ":"][i % 4], label=c.label)
    if win:
        ax.axvspan(*win, color="0.92", lw=0, zorder=0)
    ax.set_xlabel(r"$tU_\infty/c_\mathrm{ref}$")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, max(c.series["aero_tstar"].max() for c in cases))
    _ylim_after(ax, cases, key)


def _span(ax, cases, col, ylabel, win, cols):
    for i, c in enumerate(cases):
        st = c.series.get("stations")
        if st is None:
            continue
        w = win or (0.5 * st["tstar"].max(), st["tstar"].max())
        sub = st[(st["tstar"] >= w[0]) & (st["tstar"] <= w[1] + 1e-9)]
        if sub.empty:
            continue
        prof = sub.groupby("station").agg(y=("y_cp_m", "mean"), v=(col, "mean")).sort_values("y")
        n = len(prof)
        ax.plot(prof["y"] / c.series["scales"]["span"], prof["v"], color=cols[c.name], lw=0.9,
                ls=["-", "--", "-.", ":"][i % 4], marker=vp.MARKERS[i % len(vp.MARKERS)],
                markevery=max(1, n // 12), ms=2.6, mfc="white", label=c.label)
    ax.set_xlabel(r"$y/b$")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, 1)


def _tag(ax, t, where="ul"):
    x, ha = (0.03, "left") if where.endswith("l") else (0.97, "right")
    y, va = (0.95, "top") if where.startswith("u") else (0.05, "bottom")
    ax.text(x, y, f"({t})", transform=ax.transAxes, ha=ha, va=va)


def table8_sweeps() -> Path | None:
    """Levels of the Appendix A refinement sets and of the E study (from cases.yaml; no results needed)."""
    rows = []
    for set_name in CONV + ([] if SMOKE else ["physical_stiffness"]):
        if set_name not in SPEC["sets"]:
            continue
        cases, meta = conv_cases(set_name)
        levels = ", ".join(c.label for c in cases)
        T = SPEC["sets"][set_name]["cases"][0]["coupling"].get("total_time", BASE["coupling"]["total_time"])
        rows.append([CONV_TITLE.get(set_name, "Young's modulus $E$"), levels,
                     f"{meta.get('formal_order'):g}" if meta.get("formal_order") else "--", f"{float(T):g} s"])
    if not rows:
        return None
    return write_tex("table8_sweeps", "lp{9cm}cc", ["Study", "Levels (coarse to fine)", "Formal order", "Simulated time"],
                     rows, "Refinement studies of Appendix~A (one parameter refined at a time from Table~3, "
                     r"ratio $r=2$; GCI on the three finest levels) and the stiffness parameter study.",
                     "tab:sweep_levels", wide=True)


def tableA1_gci():
    rows, out, groups, data = [], [], {}, {}
    for set_name in CONV:
        cases, meta = conv_cases(set_name)
        ct = sa.convergence_table(cases, meta)
        if ct.empty or ct.get("n_levels", pd.Series(dtype=float)).max() < 2:
            continue
        data[set_name] = (cases, meta, ct)
        groups[len(rows)] = CONV_TITLE.get(set_name, set_name)
        f = lambda v, d=4: f"{v:.{d}g}" if v is not None and np.isfinite(v) else "--"  # noqa: E731
        for r in ct.itertuples():
            if r.qoi not in A_QOIS or getattr(r, "n_levels", 0) < 2:
                continue
            g = lambda k: getattr(r, k, np.nan)  # noqa: E731
            typ = str(g("convergence")) if isinstance(g("convergence"), str) else ""
            if g("p_used_formal") is True:
                typ += " ($p$ formal)"
            rows.append([sa.QOIS[r.qoi]["tex"], f(g("f1")), f(g("f2")), f(g("f3")), f(g("p_obs"), 3), f(g("f_ext")),
                         f(g("gci_fine_pct"), 3), typ])
            out.append({"set": set_name, **r._asdict()})
    if not rows:
        return None, data
    pd.DataFrame(out).drop(columns=["Index"], errors="ignore").to_csv(TAB / "tableA1_convergence_gci.csv", index=False)
    cap = (r"Observed order $p$, Richardson extrapolate $f_\mathrm{ext}$ and GCI$_\mathrm{fine}$ ($F_s=1.25$, Celik et al. "
           r"2008) of the time-averaged lift and drag coefficients, mean tip deflection and first structural frequency "
           r"($f_1$ finest). Means over $t^*\in[40,66.7]$.")
    if SMOKE:
        cap = "SMOKE TEST, NOT A RESULT. " + cap
    p = write_tex("tableA1_convergence_gci", "lccccccl", ["QoI", "$f_1$", "$f_2$", "$f_3$", "$p$", r"$f_\mathrm{ext}$",
                                                          r"GCI$_\mathrm{fine}$ [\%]", "type"], rows, cap,
                  "tab:convergence_gci", wide=True, groups=groups)
    return p, data


def figA1_convergence(data) -> Path | None:
    use = [k for k in CONV if k in data]
    if not use:
        return None
    ncol = min(3, len(use))
    nrow = int(math.ceil(len(use) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(vp.DOUBLE_COLUMN, 0.3 * vp.DOUBLE_COLUMN * nrow), squeeze=False)
    for ax, set_name in zip(axes.flat, use):
        cases, meta, ct = data[set_name]
        lev = sorted([c for c in cases if c.complete and np.isfinite(c.h)], key=lambda c: c.h)
        if len(lev) < 2:
            ax.axis("off")
            continue
        h = np.array([c.h for c in lev])
        drawn = []
        for i, q in enumerate(A_QOIS):
            fv = np.array([c.scalars.get(q, np.nan) for c in lev])
            row = ct[ct.qoi == q]
            fe = float(row["f_ext"].iloc[0]) if not row.empty and "f_ext" in row and np.isfinite(row["f_ext"].iloc[0]) else np.nan
            if np.isfinite(fe) and fe != 0:
                e, hh = np.abs(fv - fe) / abs(fe), h
            elif np.isfinite(fv[0]) and fv[0] != 0:
                e, hh = np.abs(fv[1:] - fv[0]) / abs(fv[0]), h[1:]
            else:
                continue
            ok = np.isfinite(e) & (e > 0)
            if ok.sum() < 2:
                continue
            ax.loglog(hh[ok] / h.min(), e[ok], marker=vp.MARKERS[i % len(vp.MARKERS)], ms=3, lw=0.8, mfc="white",
                      color=vp.PALETTE[i], label=sa.QOIS[q]["tex"])
            drawn.append(e[ok])
        pf = meta.get("formal_order")
        if drawn and pf:
            x = np.array([1.0, (h.max() / h.min())])
            y0 = np.nanmedian([d[0] for d in drawn])
            ax.loglog(x, y0 * x ** pf, "k--", lw=0.6, label=f"slope {pf:g}")
        ax.set_title(CONV_TITLE.get(set_name, set_name), fontsize=7)
        ax.set_xlabel(r"$h/h_\mathrm{finest}$")
        ax.set_ylabel(r"$|f_h-f_\mathrm{ext}|/|f_\mathrm{ext}|$")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.legend(fontsize=5.5, loc="lower right")
    for ax in list(axes.flat)[len(use):]:
        ax.axis("off")
    fig.tight_layout()
    return save(fig, "figA1_convergence")


def figA2_sweep_solutions() -> Path | None:
    """The solution itself for every refinement level (complements the error plot of Fig. A1).

    One row per refined parameter; columns: tip deflection and C_L against t* over the whole run (zoom on
    the averaging window inset), and the time-mean spanwise C_l(y/b) and C_d(y/b) over that window.
    Levels are coloured coarse (dark) to fine (light).
    """
    rows = []
    for set_name in CONV:
        cases, meta = sweep(set_name)
        cases = sorted(cases, key=lambda c: -c.h if np.isfinite(c.h) else 0.0)
        if len(cases) >= 2 and "stations" in cases[0].series:
            rows.append((set_name, cases, meta))
    if not rows:
        return None
    ls = ["-", "--", "-.", ":"]
    fig, axes = plt.subplots(len(rows), 4, figsize=(vp.DOUBLE_COLUMN, 0.245 * vp.DOUBLE_COLUMN * len(rows)),
                             squeeze=False)
    for r, (set_name, cases, meta) in enumerate(rows):
        a = axes[r]
        win = meta.get("mean_window_tstar") or [0.6 * cases[0].series["aero_tstar"].max(),
                                                cases[0].series["aero_tstar"].max()]
        win = (float(win[0]), float(win[1]))
        n = len(cases)
        cols = [matplotlib.cm.viridis(0.85 * i / max(1, n - 1)) for i in range(n)]
        for i, c in enumerate(cases):
            kw = dict(color=cols[i], ls=ls[i % 4], lw=0.9, label=c.label)
            a[0].plot(c.series["tip_tstar"], 1e3 * c.series["tip_sstar"], **kw)
            a[1].plot(c.series["aero_tstar"], c.series["cl"], **kw)
            st = c.series["stations"]
            sub = st[(st["tstar"] >= win[0]) & (st["tstar"] <= win[1] + 1e-9)]
            prof = sub.groupby("station").agg(y=("y_cp_m", "mean"), l=("cl_section", "mean"),
                                              d=("cd_section", "mean")).sort_values("y")
            yb = prof["y"] / c.series["scales"]["span"]
            a[2].plot(yb, prof["l"], **kw)
            a[3].plot(yb, prof["d"], **kw)
        t_end = min(c.series["aero_tstar"].max() for c in cases)
        for k, key, tkey, scale in ((0, "tip_sstar", "tip_tstar", 1e3), (1, "cl", "aero_tstar", 1.0)):
            a[k].axvspan(*win, color="0.92", lw=0, zorder=0)
            a[k].set_xlim(0, t_end)
            late = np.concatenate([scale * c.series[key][c.series[tkey] >= 2.0] for c in cases])
            late = late[np.isfinite(late)]
            lo, hi = np.percentile(late, [0.2, 99.8])
            # headroom above the curves for the zoom inset
            a[k].set_ylim(min(0.0, lo), hi + (0.75 if k == 0 else 0.9) * (hi - min(0.0, lo)))
            ins = a[k].inset_axes([0.30, 0.60, 0.50, 0.37])
            vals = []
            for i, c in enumerate(cases):
                t, v = c.series[tkey], scale * c.series[key]
                m = (t >= win[0]) & (t <= win[1] + 1e-9)
                ins.plot(t[m], v[m], color=cols[i], ls=ls[i % 4], lw=0.7)
                vals.append(v[m])
            v = np.concatenate(vals)
            v = v[np.isfinite(v)]
            lo, hi = np.percentile(v, [0.5, 99.5])
            pad = 0.12 * (hi - lo if hi > lo else abs(hi) + 1e-12)
            ins.set_xlim(*win)
            ins.set_ylim(lo - pad, hi + pad)
            ins.tick_params(labelsize=4.5, length=1.5, pad=1)
            ins.yaxis.tick_right()
            ins.patch.set_alpha(0.9)
        a[0].set_ylabel(r"$10^3\,s_\mathrm{tip}/c_\mathrm{ref}$")
        a[1].set_ylabel(r"$C_L$")
        a[2].set_ylabel(r"$\overline{C}_l$")
        a[3].set_ylabel(r"$\overline{C}_d$")
        for k in (2, 3):
            a[k].set_xlim(0, 1)
        a[2].legend(fontsize=5.2, loc="lower center", title=CONV_TITLE.get(set_name, set_name), title_fontsize=5.5,
                    handlelength=2.2)
        for k in range(4):
            _tag(a[k], f"{'abcdefgh'[r]}{k + 1}", "ul" if k < 2 else "lr")
        if r == len(rows) - 1:
            for k, xl in enumerate([r"$tU_\infty/c_\mathrm{ref}$"] * 2 + [r"$y/b$"] * 2):
                a[k].set_xlabel(xl)
    fig.tight_layout(h_pad=0.5, w_pad=0.6)
    return save(fig, "figA2_sweep_solutions")


def tableA2_stiffness() -> Path | None:
    if SMOKE or "physical_stiffness" not in SPEC["sets"]:
        return None
    cases, _ = conv_cases("physical_stiffness")
    cases = [c for c in cases if c.complete and c.scalars]
    if not cases:
        return None
    cases.sort(key=lambda c: c.x)
    f = lambda v, d=4: f"{v:.{d}g}" if v is not None and np.isfinite(v) else "--"  # noqa: E731
    rows = [[c.label, *[f(c.scalars.get(q, np.nan)) for q in ("CL_mean", "CD_mean", "s_mean", "s_peak", "f1_Hz", "log_dec")]]
            for c in cases]
    pd.DataFrame([{"case": c.name, "E": c.x, **c.scalars} for c in cases]).to_csv(TAB / "tableA2_physical_stiffness.csv",
                                                                                 index=False)
    return write_tex("tableA2_physical_stiffness", "lcccccc",
                     ["$E$", r"$\overline{C}_L$", r"$\overline{C}_D$", r"$\overline{s}^*_\mathrm{tip}$",
                      r"$s^*_\mathrm{peak}$", "$f_1$ [Hz]", r"$\delta$"], rows,
                     r"Parameter study in the plate stiffness at the Table~3 discretisation (means over "
                     r"$t^*\in[50,100]$; $f_1$ and logarithmic decrement $\delta$ of the tip response).",
                     "tab:physical_stiffness")


import matplotlib.ticker  # noqa: E402

p = table8_sweeps()
done("Table 8 (Appendix A refinement levels)", p, "" if p else "parameter_sweeps cases.yaml has no conv_* sets")
pA1, A_DATA = tableA1_gci()
if pA1 is None:
    skip("Table A1 (convergence, observed order, GCI)", "tableA1_convergence_gci", TAB,
         "conv_* sets not run (parameter_sweeps ./run.sh paper)")
    skip("Fig. A1 (convergence)", "figA1_convergence", FIG, "conv_* sets not run")
else:
    done("Table A1 (convergence, observed order, GCI)", pA1)
    p = figA1_convergence(A_DATA)
    done("Fig. A1 (convergence)", p, "" if p else "fewer than 2 completed levels")
    p = figA2_sweep_solutions()
    done("Fig. A2 (sweep solutions: tip deflection, C_L, spanwise C_l and C_d per level)", p,
         "" if p else "fewer than 2 completed levels with station loads")
p = tableA2_stiffness()
if p is None:
    skip("Table A2 (stiffness parameter study)", "tableA2_physical_stiffness", TAB, "set physical_stiffness not run")
else:
    done("Table A2 (stiffness parameter study)", p)

SW_DATA = {k: sweep(s) for k, s in SW.items()}

# %%
def fig6_dt():
    cases, meta = SW_DATA["dt"]
    tip = [c for c in cases if "tip_tstar" in c.series]
    main = [c for c in tip if not SMOKE and c.name in ("dt_0.001", "dt_0.01", "dt_0.05")] or tip[:3]
    if not main:
        return None
    ref = next((c for c in tip if c.name == "dt_0.0005"), None)
    fig, axes = plt.subplots(1, len(main), figsize=(vp.DOUBLE_COLUMN, 0.3 * vp.DOUBLE_COLUMN), sharey=True,
                             squeeze=False)
    cols = _colors(cases)
    for k, (ax, c) in enumerate(zip(axes[0], main)):
        if ref is not None:
            ax.plot(ref.series["tip_tstar"], ref.series["tip_sstar"], color="0.65", lw=1.6, label=ref.label + " (ref.)")
        ax.plot(c.series["tip_tstar"], c.series["tip_sstar"], color=cols[c.name], lw=0.9, label=c.label)
        ax.set_title(c.label)
        ax.set_xlabel(r"$tU_\infty/c_\mathrm{ref}$")
        ax.set_xlim(0, c.series["tip_tstar"].max())
        _tag(ax, "abc"[k], "lr")
        if ref is not None and k == 0:
            ax.legend(loc="lower center", fontsize=6)
    axes[0][0].set_ylabel(r"$s_\mathrm{tip}/c_\mathrm{ref}$")
    fig.tight_layout(w_pad=0.6)
    return save(fig, "fig6_dt_tip_displacement")


def fig_lift(key: str, stem: str, time_only_main: bool = False):
    cases, meta = SW_DATA[key]
    if not cases:
        return None
    win = _win(meta, cases)
    cols = _colors(cases)
    tcases = [c for c in cases if c.name != "dt_0.0005"] if time_only_main else cases
    fig, axes = plt.subplots(1, 2, figsize=(vp.DOUBLE_COLUMN, 0.36 * vp.DOUBLE_COLUMN))
    _time(axes[0], tcases, "cl", r"$C_L$", win, cols)
    _span(axes[1], cases, "cl_section", r"$\overline{C}_l(y/b)$", win, cols)
    axes[0].legend(loc="lower right", fontsize=6)
    axes[1].legend(loc="lower left", fontsize=6)
    _tag(axes[0], "a")
    _tag(axes[1], "b", "ur")
    fig.tight_layout(w_pad=1.5)
    return save(fig, stem)


def fig9_pps():
    cases, meta = SW_DATA["pps"]
    if not cases:
        return None
    win = _win(meta, cases)
    cols = _colors(cases)
    fig, axes = plt.subplots(2, 2, figsize=(vp.DOUBLE_COLUMN, 0.62 * vp.DOUBLE_COLUMN))
    _time(axes[0, 0], cases, "cl", r"$C_L$", win, cols)
    _span(axes[0, 1], cases, "cl_section", r"$\overline{C}_l(y/b)$", win, cols)
    _time(axes[1, 0], cases, "cd", r"$C_D$", win, cols)
    _span(axes[1, 1], cases, "cd_section", r"$\overline{C}_d(y/b)$", win, cols)
    axes[0, 0].legend(loc="lower right", fontsize=6)
    for ax, t, w in zip(axes.flat, "abcd", ("ul", "ur", "ul", "ur")):
        _tag(ax, t, w)
    fig.tight_layout(h_pad=0.8, w_pad=1.5)
    return save(fig, "fig9_pps_lift_drag")


def table8b_qois() -> Path | None:
    rows, out, groups = [], [], {}
    for key, title in (("dt", "Temporal discretisation"), ("nspan", "Fluid surface discretisation"),
                       ("pps", "Wake-shedding resolution")):
        cases, _ = SW_DATA[key]
        if not cases:
            continue
        groups[len(rows)] = title
        for c in cases:
            s = c.scalars
            rec = {"set": SW[key], "case": c.name, **{q: s.get(q, np.nan) for q in ("CL_mean", "CD_mean", "s_mean", "s_peak", "f1_Hz")}}
            out.append(rec)
            f = lambda v, d=4: f"{v:.{d}f}" if np.isfinite(v) else "--"  # noqa: E731
            rows.append([c.label, f(rec["CL_mean"]), f(rec["CD_mean"]), f(rec["s_mean"]), f(rec["s_peak"]),
                         f(rec["f1_Hz"], 2)])
    if not rows:
        return None
    pd.DataFrame(out).to_csv(TAB / "table8b_sweep_qois.csv", index=False)
    return write_tex("table8b_sweep_qois", "lccccc",
                     ["Case", r"$\overline{C}_L$", r"$\overline{C}_D$", r"$\overline{s}^*_\mathrm{tip}$",
                      r"$s^*_\mathrm{peak}$", "$f_1$ [Hz]"], rows,
                     r"Scalar quantities of the sensitivity cases: means over $t^*\in[50,100]$, peak tip deflection "
                     r"and first structural frequency of the tip response.", "tab:sweep_qois", groups=groups)


for item, stem, fn in (("Fig. 6 (tip displacement vs dt)", "fig6_dt_tip_displacement", fig6_dt),
                       ("Fig. 7 (C_L and spanwise C_l vs dt)", "fig7_dt_lift", lambda: fig_lift("dt", "fig7_dt_lift", True)),
                       ("Fig. 8 (C_L and spanwise C_l vs N_span)", "fig8_nspan_lift", lambda: fig_lift("nspan", "fig8_nspan_lift")),
                       ("Fig. 9 (C_L, C_D vs particles/step)", "fig9_pps_lift_drag", fig9_pps),
                       ("Table 8b (legacy sweep QoIs)", "table8b_sweep_qois", table8b_qois)):
    p = fn()
    if p is None:
        skip(item, stem, TAB if stem.startswith("table") else FIG,
             "legacy paper_* sweep not run (replaced by Appendix A conv_* sets, revision plan item 23)")
    else:
        done(item, p)

# %% [markdown]
# ## Aeroelastic instability: U-sweep and linear p-k (`studies/flutter`, revision plan P1)
#
# Table 3 plate with E = 2e7 Pa (first torsion 5.1 Hz in vacuo); the homogeneous plate has its mass
# centre on the elastic axis, so the linear p-k analysis predicts static divergence (U_D ~ 20 m/s) before
# flutter (~58 m/s). The rVPM U-sweep resolves the sub-critical static twist (Southwell extrapolation of
# U_D), the torsion damping and the post-critical response.

# %%
import flutter_analysis as fa  # noqa: E402

FL_SET = "smoke" if SMOKE else "u_sweep"


def flutter_items() -> tuple[Path | None, Path | None]:
    sd = fa.RES / FL_SET
    cases = vp.load_set(sd, require_completed=False) if sd.exists() else []
    if not cases:
        return None, None
    pk, roots = fa.load_pk()
    t = fa.sweep_table(cases, pk)
    if t.empty:
        return None, None
    sw = fa.southwell(t)
    t.to_csv(TAB / "table_flutter.csv", index=False)
    pt = fa.latex(t, sw, pk, TAB / "table_flutter.tex")
    if SMOKE:
        pt.write_text(pt.read_text().replace(r"\caption{", r"\caption{SMOKE TEST, NOT A RESULT. ", 1))
    pf = fa.figure(cases, t, sw, pk, roots, path=FIG / "fig_flutter")
    plt.close("all")
    return pt, pf


pt, pf = flutter_items()
if pt is None:
    skip("Table flutter (U-sweep)", "table_flutter", TAB, f"flutter set {FL_SET} not run (flutter ./run.sh paper)")
    skip("Fig. flutter (U-sweep)", "fig_flutter", FIG, f"flutter set {FL_SET} not run")
else:
    done("Table flutter (U-sweep)", pt)
    done("Fig. flutter (U-sweep)", pf)

# %% [markdown]
# ## Finite-rotation plate: verification gate (`studies/finite_rotations`, TODO 2)

# %%
copy_table("Table finite-rotation gate", STUDIES / "finite_rotations" / "tables" / "finite_rotation_gate.tex",
           "table_finite_rotation_gate", "run finite_rotations ./run.sh paper", allow_smoke=True)

# %% [markdown]
# ## Report

# %%
rep = pd.DataFrame(REPORT)
(TAB / "paper_results_report.md").write_text(
    f"# Paper results ({'SMOKE TEST, not results' if SMOKE else 'paper'})\n\n" + rep.to_markdown(index=False) + "\n")
print(rep.to_string(index=False))

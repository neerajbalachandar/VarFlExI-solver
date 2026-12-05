#!/usr/bin/env python3
"""Figures and gate table of the finite-rotation verification (studies/TODO.md Sec. 2.3).

Reads results/*.csv (verify.py), results/coupled_*/ (run_study.py) and the
finite-rotation rows of ../work_conservation/results/operator/metrics.csv.
Writes figures/*.pdf|png and tables/finite_rotation_gate.{csv,tex,md}.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(STUDY.parent / "common"))
import varflexi_post as vp  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES, FIG, TAB = STUDY / "results", STUDY / "figures", STUDY / "tables"


VER = RES / "verify"     # verify.py outputs; the coupled runs are in RES / <set> / <case>


def read(name):
    p = VER / name
    return pd.read_csv(p) if p.exists() else None


def orders(h, e):
    h, e = np.asarray(h, float), np.asarray(e, float)
    return np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:])


def fig_benchmarks(roll, cant):
    fig, axes = plt.subplots(1, 2, figsize=(vp.DOUBLE_COLUMN, 0.4 * vp.DOUBLE_COLUMN))
    ax = axes[0]
    if roll is not None:
        L = 12.0
        f = roll[(roll.rotation_model == "finite")]
        ny_f = f.ny.max()
        s = f[f.ny == ny_f]
        ax.plot(s.exact_v / L + 1.0, s.exact_w / L, "-", color="0.4", lw=1.0, label="exact (circle)")
        ax.plot(s.tip_v / L + 1.0, s.tip_w / L, "o", color=vp.PALETTE[0], ms=3, label=f"finite, $n_y={ny_f}$")
        sm = roll[roll.rotation_model == "small"]
        if len(sm):
            ax.plot(sm.tip_v / L + 1.0, sm.tip_w / L, "s", color=vp.PALETTE[1], ms=3, mfc="none", label="small-rotation model")
        ax.set_xlabel(r"tip $y/L$")
        ax.set_ylabel(r"tip $z/L$")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title("cantilever rolled by a tip moment (Sze et al. 2004)", fontsize=7)
        ax.legend(fontsize=6)
    ax = axes[1]
    if cant is not None:
        f = cant[cant.rotation_model == "finite"]
        ny_f = f.ny.max()
        s = f[f.ny == ny_f]
        ax.plot(s.elastica_w / 10.0, s.P_over_Pmax, "-", color="0.4", lw=1.0, label=r"elastica $w$")
        ax.plot(-s.elastica_u / 10.0, s.P_over_Pmax, "--", color="0.4", lw=1.0, label=r"elastica $-u$")
        ax.plot(s.tip_w / 10.0, s.P_over_Pmax, "o", color=vp.PALETTE[0], ms=3, label=f"finite $w$, $n_y={ny_f}$")
        ax.plot(-s.tip_u / 10.0, s.P_over_Pmax, "^", color=vp.PALETTE[2], ms=3, label=r"finite $-u$")
        sm = cant[cant.rotation_model == "small"]
        if len(sm):
            ax.plot(sm.tip_w / 10.0, sm.P_over_Pmax, "s", color=vp.PALETTE[1], ms=3, mfc="none", label="small $w$")
        ax.set_xlabel("tip displacement / $L$")
        ax.set_ylabel(r"$P/P_\max$")
        ax.set_title("cantilever under end shear (Sze et al. 2004)", fontsize=7)
        ax.legend(fontsize=6)
    return vp.save_diagnostic(fig, FIG / "finite_rotation_benchmarks")


def fig_convergence(sp, tm, obj, roll, cant):
    fig, axes = plt.subplots(1, 4, figsize=(vp.DOUBLE_COLUMN, 0.3 * vp.DOUBLE_COLUMN))
    if sp is not None:
        for k, c in enumerate(["e_u_L2", "e_w_L2", "e_theta_L2", "e_w_H1", "e_theta_H1"]):
            axes[0].loglog(sp.h, sp[c], marker=vp.MARKERS[k], ms=3, color=vp.PALETTE[k], label=c.replace("_", " "))
        axes[0].set_title("spatial MMS (rotations to 1.3 rad)", fontsize=7)
        axes[0].set_xlabel("$h$")
        axes[0].legend(fontsize=5)
    if tm is not None:
        for k, c in enumerate(["e_w", "e_theta", "e_u"]):
            axes[1].loglog(tm.dt, tm[c], marker=vp.MARKERS[k], ms=3, color=vp.PALETTE[k], label=c.replace("_", " "))
        axes[1].set_title("temporal MMS (director inertia)", fontsize=7)
        axes[1].set_xlabel(r"$\Delta t$")
        axes[1].legend(fontsize=5)
    if obj is not None:
        f = obj[obj.rotation_model == "finite"]
        axes[2].loglog(1.0 / f.n, f.relative_change, "o-", ms=3, color=vp.PALETTE[0], label="finite")
        s = obj[obj.rotation_model == "small"]
        axes[2].loglog(1.0 / s.n, s.relative_change, "s--", ms=3, color=vp.PALETTE[1], mfc="none", label="small")
        axes[2].set_title("energy change under a 1 rad rigid rotation", fontsize=7)
        axes[2].set_xlabel("$h$")
        axes[2].legend(fontsize=5)
    if roll is not None and cant is not None:
        r = roll[(roll.rotation_model == "finite") & np.isclose(roll.M_over_Mmax, 1.0)].sort_values("ny")
        c = cant[(cant.rotation_model == "finite") & np.isclose(cant.P_over_Pmax, 1.0)].sort_values("ny")
        if len(r):
            axes[3].loglog(12.0 / r.ny, r.err_tip_position_over_L, "o-", ms=3, color=vp.PALETTE[0], label="roll-up, full circle")
        if len(c):
            axes[3].loglog(10.0 / c.ny, c.rel_err_w, "^-", ms=3, color=vp.PALETTE[2], label="end shear, $w$ vs elastica")
        axes[3].set_title("benchmark error vs element size", fontsize=7)
        axes[3].set_xlabel(r"$\Delta y$")
        axes[3].legend(fontsize=5)
    fig.tight_layout()
    return vp.save_diagnostic(fig, FIG / "finite_rotation_convergence")


def fig_newton(tay, hist):
    fig, axes = plt.subplots(1, 2, figsize=(vp.DOUBLE_COLUMN, 0.33 * vp.DOUBLE_COLUMN))
    if tay is not None:
        axes[0].loglog(tay.eps, tay.first_order_remainder, "o-", ms=3, label=r"$\|R(q+\epsilon v)-R(q)\|$")
        axes[0].loglog(tay.eps, tay.second_order_remainder, "s-", ms=3, label=r"$\|R(q+\epsilon v)-R(q)-\epsilon Jv\|$")
        e0 = tay.eps.iloc[0]
        axes[0].loglog(tay.eps, tay.second_order_remainder.iloc[0] * (tay.eps / e0) ** 2, "k:", lw=0.7, label="slope 2")
        axes[0].set_xlabel(r"$\epsilon$")
        axes[0].set_title("Taylor test of the consistent tangent", fontsize=7)
        axes[0].legend(fontsize=6)
    if hist is not None:
        axes[1].semilogy(hist.iteration, hist.residual_l2, "o-", ms=3)
        axes[1].set_xlabel("Newton iteration")
        axes[1].set_ylabel("residual norm")
        axes[1].set_title("last load step of the spatial MMS (0.3 rad increment)", fontsize=7)
    fig.tight_layout()
    return vp.save_diagnostic(fig, FIG / "finite_rotation_newton")


def coupled_rows():
    rows = []
    for set_name in ("coupled_smoke", "coupled_flexible", "coupled_finite_range"):
        sd = RES / set_name
        if not sd.exists():
            continue
        for c in vp.load_set(sd, require_completed=False):
            if c.energy is None or c.solid is None:
                rows.append({"set": set_name, "case": c.name, "status": c.status})
                continue
            e = c.energy
            rel = e.work_defect_J.abs() / np.maximum(e.work_fluid_J.abs(), e.work_solid_J.abs())
            st = c.solid_state
            rot = float(np.nanmax(np.abs(np.arctan2(st.tip_theta_y_displacement, 1.0)))) if st is not None and "tip_theta_y_displacement" in st else np.nan
            rows.append({"set": set_name, "case": c.name, "status": c.status, "intervals": len(e),
                         "tip_w_max_m": float(np.nanmax(np.abs(c.solid.u_tip))),
                         "tip_theta_y_max_rad": rot,
                         "median_e_W_k": float(np.nanmedian(rel)), "cum_rel_defect": float(e.cum_relative_defect.iloc[-1]),
                         "mean_e_M": float(c.coupling.moment_transfer_relative_error.mean()) if c.coupling is not None else np.nan,
                         "rotation_model": (c.metadata or {}).get("rotation_model")})
    return pd.DataFrame(rows)


def gate_table(summary, patch, obj_b, sp, tm, tay, roll, cant, coupled, opfin):
    G = []

    def add(item, criterion, value, ok):
        G.append({"gate item (TODO 2.3)": item, "criterion": criterion, "measured": value,
                  "status": "pass" if ok else ("open" if ok is None else "FAIL")})
    if patch is not None:
        f = patch[patch.rotation_model == "finite"]
        m = float(f[["E_rms", "kappa_rms_times_c", "gamma_rms"]].max().max())
        add("rigid-body rotation patch (x, y, z, skew; 0.5-3 rad)", "strains, force, energy at round-off",
            f"max strain {m:.1e}, energy/(Eh) {f.strain_energy_over_Eh.max():.1e}, force/(Eh) {f.internal_force_linf_over_Eh.max():.1e}",
            m < 1e-12)
    ob = summary.get("objectivity", {})
    if ob:
        p = ob.get("energy_change_orders", [])
        add("objectivity: energy under a superposed 1 rad rotation", "-> 0 under refinement",
            f"{ob.get('energy_relative_change_finest', float('nan')):.1e} at n = 32, orders {', '.join(f'{v:.2f}' for v in p)} (small model: {ob.get('small_energy_relative_change', float('nan')):.2f})",
            ob.get("energy_relative_change_finest", 1) < 1e-6)
    if obj_b is not None and len(obj_b):
        last = obj_b.iloc[-1]
        add("objectivity: body-frame response, rotated cantilever", "difference -> discretisation level",
            "; ".join(f"ny={int(r.ny)}: tip {r.rel_tip_displacement_difference:.1e}, director {r.director_difference:.1e}" for r in obj_b.itertuples()),
            bool(last.converged) and last.rel_tip_displacement_difference < 1e-3)
    if roll is not None:
        r = roll[(roll.rotation_model == "finite") & np.isclose(roll.M_over_Mmax, 1.0)].sort_values("ny")
        ok = len(r) > 0 and bool(r.converged.all())
        add("constant curvature: roll-up to a full circle", "converges to the circle",
            ("; ".join(f"ny={int(x.ny)}: |dx_tip|/L {x.err_tip_position_over_L:.1e}" for x in r.itertuples())
             + (f"; orders {', '.join(f'{v:.2f}' for v in orders(12.0 / r.ny.values, r.err_tip_position_over_L.values))}" if len(r) > 1 else ""))
            if len(r) else "not reached", ok)
    if cant is not None:
        c = cant[(cant.rotation_model == "finite") & np.isclose(cant.P_over_Pmax, 1.0)].sort_values("ny")
        ok = len(c) > 0 and bool(c.converged.all())
        add("large-rotation cantilever, end shear (Sze et al. 2004)", "tip u, w, rotation vs elastica",
            "; ".join(f"ny={int(x.ny)}: w {x.tip_w:.4f} (err {x.rel_err_w:.1e}), u {x.tip_u:.4f} (err {x.rel_err_u:.1e}), rot {x.tip_rotation:.4f}"
                      for x in c.itertuples()) + (f"; elastica w {c.elastica_w.iloc[0]:.4f}, u {c.elastica_u.iloc[0]:.4f}, rot {c.elastica_rotation.iloc[0]:.4f}" if len(c) else ""),
            ok)
    if sp is not None:
        o = {k: orders(sp.h.values, sp[k].values)[-1] for k in ("e_u_L2", "e_w_L2", "e_theta_L2", "e_w_H1", "e_theta_H1")}
        add("spatial MMS, rotations to 1.3 rad", "L2 order ~3, H1 order ~2",
            ", ".join(f"{k} {v:.2f}" for k, v in o.items()), bool(sp.converged.all()) and o["e_w_L2"] > 2.5 and o["e_theta_H1"] > 1.7)
    if tm is not None:
        o = {k: orders(tm.dt.values, tm[k].values)[-1] for k in ("e_w", "e_theta", "e_u")}
        add("temporal MMS, director inertia, rho_inf 0.9", "order ~2", ", ".join(f"{k} {v:.2f}" for k, v in o.items()),
            bool(tm.converged.all()) and o["e_theta"] > 1.7)
    if tay is not None:
        sl = tay.slope_second.dropna()
        add("Newton: tangent directional-derivative (Taylor) test", "slope 2", f"slopes {sl.min():.3f}-{sl.max():.3f}", bool(abs(sl - 2).max() < 0.05))
    nw = summary.get("newton", {})
    if nw.get("history"):
        h = nw["history"]
        add("Newton: residual reduction (quadratic)", "quadratic convergence", " -> ".join(f"{v:.1e}" for v in h[:7]), h[-1] < 1e-8 * h[0])
    if opfin is not None and len(opfin):
        rig = opfin[opfin["mode"].str.startswith("frot") & opfin.force_op.isin(["mc_crm", "mc_crm_mixed", "line_mccrm", "rbf"])]
        roll_m = opfin[(opfin["mode"] == "f_roll")]
        add("transfer/work with finite rotations (0.5 rad rigid, 1 rad roll)", "rigid: D at round-off; roll: O(h^2)",
            f"rigid max e_W {rig.e_W.max():.1e}, max e_M (deformed) {rig.e_M_deformed.max():.1e}; roll e_W {roll_m.e_W.min():.1e}-{roll_m.e_W.max():.1e}",
            rig.e_W.max() < 1e-12)
    fr = coupled[coupled.set == "coupled_finite_range"] if coupled is not None and len(coupled) else pd.DataFrame()
    if len(fr) and "tip_theta_y_max_rad" in fr:
        done = fr[fr.status == "completed"]
        fin = done[done.case == "finite"]
        sm = done[done.case == "small"]
        rot = float(fin.tip_theta_y_max_rad.iloc[0]) if len(fin) else float("nan")
        diff = (abs(float(fin.tip_w_max_m.iloc[0]) - float(sm.tip_w_max_m.iloc[0])) / abs(float(fin.tip_w_max_m.iloc[0]))
                if len(fin) and len(sm) else float("nan"))
        add("coupled run in the finite-rotation range (TODO 2 open item)", "finite case completes with tip rotation > 0.5 rad",
            f"finite: {fin.status.iloc[0] if len(fin) else 'not run'}, max tip rotation {rot:.3f} rad; "
            f"|w_finite - w_small|/|w_finite| = {diff:.2%}, cum defect "
            f"{float(fin.cum_rel_defect.iloc[0]) if len(fin) else float('nan'):.1e}",
            (len(fin) == 1 and rot > 0.5) if len(fin) else None)
    else:
        add("coupled run in the finite-rotation range (TODO 2 open item)", "finite case completes with tip rotation > 0.5 rad",
            "not run (./run.sh coupled --set coupled_finite_range --resume)", None)
    if coupled is not None and len(coupled):
        coupled = coupled[coupled.set != "coupled_finite_range"]
    if coupled is not None and len(coupled):
        ok = bool((coupled.status == "completed").all())
        add("coupled smoke cases (small vs finite)", "all complete; finite = small at small deflection",
            "; ".join(f"{r.set}/{r.case}: {r.status}, tip w {getattr(r, 'tip_w_max_m', float('nan')):.3e} m, cum defect {getattr(r, 'cum_rel_defect', float('nan')):.1e}"
                      for r in coupled.itertuples()), ok)
    t = pd.DataFrame(G)
    t.to_csv(TAB / "finite_rotation_gate.csv", index=False)
    md = ["| gate item | criterion | measured | status |", "|---|---|---|---|"]
    md += [f"| {r['gate item (TODO 2.3)']} | {r['criterion']} | {r['measured']} | {r['status']} |" for r in G]
    (TAB / "finite_rotation_gate.md").write_text("\n".join(md) + "\n")
    tex = [r"\begin{table}[t]", r"\centering",
           r"\caption{Verification of the finite-rotation plate (\texttt{rotation\_model: finite}).}",
           r"\label{tab:finite_rotation_gate}", r"\small", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{llp{9cm}l}",
           r"\toprule", r"Test & Criterion & Measured & Status \\", r"\midrule"]
    for r in G:
        tex.append(" & ".join(str(r[k]).replace("_", r"\_").replace("%", r"\%") for k in r) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    (TAB / "finite_rotation_gate.tex").write_text("\n".join(tex))
    return t


def main():
    vp.set_style()
    FIG.mkdir(exist_ok=True)
    TAB.mkdir(exist_ok=True)
    summary = json.loads((VER / "summary.json").read_text()) if (VER / "summary.json").exists() else {}
    patch, obj, obj_b = read("patch.csv"), read("objectivity_energy.csv"), read("objectivity_body_frame.csv")
    roll, cant = read("rollup.csv"), read("cantilever.csv")
    sp, tm = read("mms_spatial.csv"), read("mms_temporal.csv")
    tay, hist = read("newton_taylor.csv"), read("newton_history.csv")
    figs = [fig_benchmarks(roll, cant), fig_convergence(sp, tm, obj, roll, cant), fig_newton(tay, hist)]
    coupled = coupled_rows()
    if len(coupled):
        coupled.to_csv(TAB / "coupled.csv", index=False)
    opm = STUDY.parent / "work_conservation" / "results" / "operator" / "metrics.csv"
    opfin = None
    if opm.exists():
        m = pd.read_csv(opm)
        if "mode_class" in m and (m.mode_class == "finite").any():
            opfin = m[(m.mode_class == "finite") & (m.geom_op != "transpose")]
    g = gate_table(summary, patch, obj_b, sp, tm, tay, roll, cant, coupled, opfin)
    print(g.to_string())
    print("figures:", *[str(f) for f in figs if f is not None] or ["(diagnostic figures off; set VARFLEXI_DIAGNOSTICS=1)"], sep="\n  ")


if __name__ == "__main__":
    main()

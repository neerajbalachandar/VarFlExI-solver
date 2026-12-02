#!/usr/bin/env python3
"""Work-conservation study: figures and tables (paper Sec. 3.3-3.5, 4.1, Table 4).

Reads ``results/operator/`` (operator_verification.py) and the coupled cases in
``results/<set>/<case>/`` (run_study.py), and writes

* figures/rigid_mode_defect.pdf      (a) rigid-mode work defect per operator pair
* figures/deformation_convergence.pdf (b) e_W vs n_span, deformation modes, slope-2 triangles
* figures/accuracy_vs_conservation.pdf (c) geometry error vs work defect: separate G vs transpose
* figures/coupled_energy_defect.pdf  (d) coupled runs: per-interval and cumulative interface defect
* tables/table4_transfer.tex/.csv    replacement for paper Table 4 (identity column labelled)
* tables/observed_orders.tex/.csv    observed orders of e_W (deformation modes)
* tables/stencil_moments.csv         MC-CRM / RBF transpose-stencil moments (Theorem 2, A3)
* tables/coupled_<set>.tex/.csv      coupled-run summary per operator pair
* tables/summary.json                key numbers quoted in README.md / the report

Metric definitions (operator_verification.py): D = F.(G dq) - (T_F F).dq;
e_W = |D| / sum_a |F_a| U_a (U_a: panel displacement scale), e_W_paper =
|D| / max(|dW_f|, |dW_s|); e_F, e_M as paper Eqs. (47)-(49) (moment about the
global origin); e_W_identity_adjoint is the former metric, an algebraic
identity (audit F14), reported only to show that it carries no information.

Usage (from the study folder):  python analysis/work_conservation_analysis.py [--sets smoke,operators]
"""

from __future__ import annotations

import argparse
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

OP = STUDY / "results" / "operator"
FIG = STUDY / "figures"
TAB = STUDY / "tables"
FLOOR = 1e-17          # plotting floor for exact zeros / round-off

FORCE_LABEL = {"crm": "CRM", "mc_crm": "MC-CRM", "mc_crm_mixed": r"MC-CRM+$\mu$", "rbf": "RBF",
               "rbf_shepard": "Shepard (pre-F15)"}
GEOM_LABEL = {"crm": "CRM", "rbf": "RBF", "transpose": r"$T_F^{T}$"}
PAIRS = [("crm", "crm"), ("mc_crm", "crm"), ("mc_crm_mixed", "crm"), ("mc_crm", "rbf"), ("rbf", "rbf"),
         ("rbf", "crm"), ("rbf_shepard", "crm"), ("crm", "transpose"), ("mc_crm", "transpose"),
         ("mc_crm_mixed", "transpose"), ("rbf", "transpose")]
N_SEPARATE = 7   # pairs before the transpose ones
RIGID = ["tx", "ty", "tz", "rx", "ry", "rz"]
RIGID_LABEL = {"tx": "$t_x$", "ty": "$t_y$", "tz": "$t_z$", "rx": r"$\theta_x$", "ry": r"$\theta_y$", "rz": r"$\theta_z$"}
DEFORM = ["bending", "twist_mid", "mms_target", "camber"]
DEFORM_LABEL = {"bending": "spanwise bending", "twist_mid": "twist about mid-chord", "twist_bv": "twist about bound vortex",
                "mms_target": "MMS plate target", "camber": "chordwise camber", "affine": "affine", "random_smooth": "random smooth"}


def pair_label(f, g):
    return f"{FORCE_LABEL[f]} / {GEOM_LABEL[g]}"


def load_operator():
    if not (OP / "metrics.csv").exists():
        raise SystemExit(f"{OP}/metrics.csv missing: run ./run.sh operator first")
    m = pd.read_csv(OP / "metrics.csv")
    w = pd.read_csv(OP / "wrench.csv")
    s = pd.read_csv(OP / "stencil_moments.csv") if (OP / "stencil_moments.csv").exists() else None
    o = pd.read_csv(OP / "operators.csv")
    rep = json.loads((OP / "replica_check.json").read_text()) if (OP / "replica_check.json").exists() else {}
    return m, w, s, o, rep


# --------------------------------------------------------------------------- (a)
def fig_rigid(m):
    """Max over levels and both mesh families of the rigid-mode defect, random forces."""
    r = m[(m.mode_class == "rigid") & (m.force == "random") & (m.family != "baseline")]
    fig, ax = plt.subplots(figsize=(vp.DOUBLE_COLUMN, 0.42 * vp.DOUBLE_COLUMN))
    nb = len(RIGID)
    width = 0.8 / nb
    labels = []
    for k, (f, g) in enumerate(PAIRS):
        sub = r[(r.force_op == f) & (r.geom_op == g)]
        labels.append(pair_label(f, g).replace(" / ", "\n/ "))
        for j, mode in enumerate(RIGID):
            v = sub[sub["mode"] == mode].e_W.max()
            v = max(float(v), FLOOR) if np.isfinite(v) else np.nan
            ax.bar(k - 0.4 + (j + 0.5) * width, v, width=width * 0.92, color=vp.PALETTE[j],
                   label=RIGID_LABEL[mode] if k == 0 else None, bottom=FLOOR * 0.1, edgecolor="none")
    ax.set_yscale("log")
    ax.set_ylim(FLOOR * 0.5, 1e3)
    ax.axhline(np.finfo(float).eps, color="0.4", lw=0.6, ls=":")
    ax.text(len(PAIRS) - 0.5, np.finfo(float).eps * 2.0, "machine $\\epsilon$", ha="right", va="bottom", fontsize=6, color="0.3")
    ax.set_xticks(range(len(PAIRS)))
    ax.set_xticklabels(labels, fontsize=6)
    ax.set_ylabel(r"$e_W = |D| / \sum_a |\mathbf{F}_a| U_a$")
    ax.axvline(N_SEPARATE - 0.5, color="0.6", lw=0.5)
    ax.text((N_SEPARATE - 1) / 2, 60, "separate geometry operator $G$ (no transpose)", ha="center", fontsize=6.5)
    ax.text((N_SEPARATE + len(PAIRS) - 1) / 2, 60, r"transpose $G = T_F^{T}$", ha="center", fontsize=6.5)
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, 0.93), fontsize=6.5, handlelength=1.0, columnspacing=1.0)
    return vp.savefig(fig, FIG / "rigid_mode_defect")


# --------------------------------------------------------------------------- (b)
def slope_triangle(ax, x0, y0, slope=2.0, factor=2.0, label="2"):
    x1 = x0 * factor
    y1 = y0 * factor ** (-slope)
    ax.plot([x0, x1, x1, x0], [y0, y0, y1, y0], color="0.3", lw=0.6)
    ax.text(x1 * 1.05, math.sqrt(y0 * y1), label, fontsize=6, va="center")


def fig_convergence(m, family="matched"):
    d = m[(m.force == "elliptic") & (m.family == family)]
    pairs = [("crm", "crm"), ("mc_crm", "crm"), ("mc_crm_mixed", "crm"), ("rbf", "rbf"), ("rbf", "crm"), ("mc_crm", "rbf")]
    fig, axes = plt.subplots(1, len(DEFORM), figsize=(vp.DOUBLE_COLUMN, 0.33 * vp.DOUBLE_COLUMN), sharey=True)
    for ax, mode in zip(axes, DEFORM):
        for k, (f, g) in enumerate(pairs):
            s = d[(d["mode"] == mode) & (d.force_op == f) & (d.geom_op == g)].sort_values("n_span")
            ax.loglog(s.n_span, np.maximum(s.e_W, 1.3e-9), marker=vp.MARKERS[k], color=vp.PALETTE[k],
                      label=pair_label(f, g), ms=3)
        if mode != "camber":
            slope_triangle(ax, 50, 2e-6, slope=-2.0, factor=2.0, label="2")
        ax.set_title(DEFORM_LABEL[mode], fontsize=7)
        ax.set_xlabel(r"$n_\mathrm{span}$")
        ax.set_xticks([10, 20, 40, 80, 160])
        ax.set_xticklabels(["10", "20", "40", "80", "160"])
        ax.set_ylim(1e-9, 2.0)
    axes[0].set_ylabel(r"$e_W$  (points on the lower axis: $<10^{-9}$)")
    axes[0].legend(fontsize=5.5, loc="lower left")
    fig.suptitle(f"Interface work defect under spanwise refinement ({family} meshes, elliptic load)", fontsize=7, y=1.02)
    return vp.savefig(fig, FIG / f"deformation_convergence_{family}")


# --------------------------------------------------------------------------- (c)
def fig_tradeoff(m):
    d = m[(m.force == "elliptic") & (m.family == "matched") & m["mode"].isin(["bending", "twist_mid", "mms_target"])]
    fig, ax = plt.subplots(figsize=(vp.SINGLE_COLUMN, 0.85 * vp.SINGLE_COLUMN))
    combos = [("mc_crm", "crm", "o"), ("mc_crm_mixed", "crm", "D"), ("rbf", "rbf", "s"), ("crm", "crm", "^"),
              ("crm", "transpose", "^"), ("mc_crm", "transpose", "o"), ("mc_crm_mixed", "transpose", "D"),
              ("rbf", "transpose", "s")]
    for k, (f, g, mk) in enumerate(combos):
        s = d[(d.force_op == f) & (d.geom_op == g)]
        transpose = g == "transpose"
        x = s.transpose_geom_err_rel if transpose else s.geom_err_rel
        y = np.maximum(s.e_W, FLOOR)
        sizes = 4 + 10 * np.log2(s.n_span / 10.0)
        col = vp.PALETTE[{"mc_crm": 0, "rbf": 2, "crm": 1, "mc_crm_mixed": 3}[f]]
        ax.scatter(np.maximum(x, FLOOR), y, s=sizes, marker=mk, facecolors="none" if transpose else col,
                   edgecolors=col, lw=0.7, label=pair_label(f, g))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"geometry error at $x_a$, $\|\delta\mathbf{x}-\delta\mathbf{u}(x_a)\|/\|\delta\mathbf{u}(x_a)\|$")
    ax.set_ylabel(r"work defect $e_W$")
    ax.set_ylim(FLOOR * 0.3, 3)
    ax.legend(fontsize=5.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_title("filled: separate $G$; open: transpose. Size $\\propto\\log n_\\mathrm{span}$;\nmodes: bending, twist, MMS target", fontsize=6)
    return vp.savefig(fig, FIG / "accuracy_vs_conservation")


# --------------------------------------------------------------------------- tables
def fmt(v, nd=1):
    if v is None or not np.isfinite(v):
        return "--"
    if v == 0:
        return "0"
    if abs(v) < FLOOR * 10:
        return r"$<10^{-16}$"
    e = int(math.floor(math.log10(abs(v))))
    mnt = round(v / 10 ** e, nd)
    if abs(mnt) >= 10.0:
        mnt, e = mnt / 10.0, e + 1
    return f"${mnt:.{nd}f}\\times10^{{{e}}}$"


def observed_orders(m):
    rows = []
    for fam in ("matched", "nonmatching"):
        d = m[(m.force == "elliptic") & (m.family == fam)]
        for (f, g) in PAIRS:
            for mode in ["bending", "twist_mid", "twist_bv", "mms_target", "camber"]:
                s = d[(d.force_op == f) & (d.geom_op == g) & (d["mode"] == mode)].sort_values("n_span")
                if len(s) < 2:
                    continue
                e = s.e_W.values
                n = s.n_span.values
                p = vp.observed_order(1.0 / n, e)
                rows.append({"family": fam, "force_op": f, "geom_op": g, "mode": mode,
                             **{f"e_W_n{int(k)}": float(v) for k, v in zip(n, e)},
                             "order_finest": float(p[-1]) if len(p) else np.nan,
                             "order_mean_last2": float(np.mean(p[-2:])) if len(p) > 1 else np.nan})
    return pd.DataFrame(rows)


def table4(m, w, fam="baseline", n=80):
    """Replacement for paper Table 4 on the Table 3 discretisation (n_span 80, 50x150 plate)."""
    d = m[(m.family == fam) & (m.n_span == n)]
    rows = []
    for (f, g) in PAIRS:
        s = d[(d.force_op == f) & (d.geom_op == g)]
        we = w[(w.family == fam) & (w.n_span == n) & (w.force_op == f) & (w.force == "elliptic")]
        el = s[s.force == "elliptic"]
        rnd = s[s.force == "random"]
        rows.append({
            "force_op": f, "geom_op": g,
            "e_F": float(we.e_F.iloc[0]), "e_M": float(we.e_M.iloc[0]), "e_My_chord": float(we.e_My_chord.iloc[0]),
            "e_W_rigid_max": float(rnd[rnd.mode_class == "rigid"].e_W.max()),
            "e_W_bending": float(el[el["mode"] == "bending"].e_W.iloc[0]),
            "e_W_twist": float(el[el["mode"] == "twist_mid"].e_W.iloc[0]),
            "e_W_mms": float(el[el["mode"] == "mms_target"].e_W.iloc[0]),
            "e_W_camber": float(el[el["mode"] == "camber"].e_W.iloc[0]),
            "geom_rms_twist": float((el[el["mode"] == "twist_mid"].transpose_geom_err_rel if g == "transpose"
                                     else el[el["mode"] == "twist_mid"].geom_err_rel).iloc[0]),
            "identity_metric_max": float(s.e_W_identity_adjoint.max()),
        })
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "table4_transfer.csv", index=False)
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Interface transfer on the Table~3 discretisation ($n_\mathrm{span}=80$, $50\times150$ plate). "
             r"$e_F$, $e_M$: force and moment residuals, Eqs.~(47)--(49) (moment about the global origin); "
             r"$e_{M_y}$: pitching residual about the root quarter chord over $|\sum F_z|\,c$. "
             r"$e_W=|D|/\sum_a|\mathbf F_a|U_a$ with $D=\mathbf F\cdot(\mathsf G\,\delta\mathbf q)-(T_F\mathbf F)\cdot\delta\mathbf q$ "
             r"the interface work defect of the fluid geometry the solver actually uses (rigid: max over 3 translations and 3 rotations, random loads; "
             r"deformations: elliptic load). MC-CRM+$\mu$: MC-CRM with the opt-in zero mixed-moment constraint (\texttt{crm\_mixed\_moment\_constraint}). Geometry: RMS error of the force-point displacement, twist mode. "
             r"The last column is the former ``work conservation'' metric, an adjoint identity that is round-off for any operator "
             r"and is not a conservation measure.}",
             r"\label{tab:transfer}", r"\small", r"\begin{tabular}{llccccccccc}", r"\toprule",
             r"Loads & Geometry & $e_F$ & $e_M$ & $e_{M_y}$ & $e_W^\mathrm{rigid}$ & $e_W^\mathrm{bend}$ & $e_W^\mathrm{twist}$ & $e_W^\mathrm{camber}$ & geom.\ err. & identity (not cons.) \\",
             r"\midrule"]
    for r in t.itertuples():
        lines.append(" & ".join([FORCE_LABEL[r.force_op], GEOM_LABEL[r.geom_op], fmt(r.e_F), fmt(r.e_M), fmt(r.e_My_chord),
                                 fmt(r.e_W_rigid_max), fmt(r.e_W_bending), fmt(r.e_W_twist), fmt(r.e_W_camber),
                                 fmt(r.geom_rms_twist), fmt(r.identity_metric_max)]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (TAB / "table4_transfer.tex").write_text("\n".join(lines))
    return t


def orders_table(orders):
    orders.to_csv(TAB / "observed_orders.csv", index=False)
    sel = orders[orders["mode"].isin(["bending", "twist_mid", "mms_target"]) & (orders.geom_op != "transpose")
                 & orders.force_op.isin(["crm", "mc_crm", "mc_crm_mixed", "rbf"])]
    lines = [r"\begin{tabular}{lllcc}", r"\toprule",
             r"Mesh & Loads / geometry & Mode & $e_W(n_\mathrm{span}=160)$ & observed order (80$\to$160) \\", r"\midrule"]
    for r in sel.itertuples():
        lines.append(f"{r.family} & {pair_label(r.force_op, r.geom_op)} & {DEFORM_LABEL[r.mode]} & "
                     f"{fmt(getattr(r, 'e_W_n160', np.nan))} & {r.order_finest:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (TAB / "observed_orders.tex").write_text("\n".join(lines))


# --------------------------------------------------------------------------- (d) coupled
def coupled(sets):
    out = {}
    cases_all = []
    for set_name in sets:
        sd = STUDY / "results" / set_name
        if not sd.exists():
            continue
        cases = vp.load_set(sd, require_completed=False)
        cases = [c for c in cases if c.energy is not None and len(c.energy) > 0]
        if cases:
            cases_all.append((set_name, cases))
    if not cases_all:
        print("[analysis] no coupled results yet")
        return out
    fig, axes = plt.subplots(len(cases_all), 3, figsize=(vp.DOUBLE_COLUMN, 0.33 * vp.DOUBLE_COLUMN * len(cases_all)),
                             squeeze=False)
    for row, (set_name, cases) in enumerate(cases_all):
        rows = []
        for k, c in enumerate(cases):
            e = c.energy
            lab = c.manifest.get("notes", {}).get("label", c.name)
            t = e.t_end_s.values
            col, mk = vp.PALETTE[k % len(vp.PALETTE)], vp.MARKERS[k % len(vp.MARKERS)]
            rel = e.relative_defect if "relative_defect" in e else (e.work_defect_J.abs() / np.maximum(
                np.abs(e.work_fluid_J), np.abs(e.work_solid_J)))
            axes[row, 0].semilogy(t, np.maximum(rel, FLOOR), color=col, marker=mk, ms=2, lw=0.7, markevery=max(1, len(t) // 15), label=lab)
            axes[row, 1].plot(t, e.cum_defect_J * 1e6, color=col, lw=0.9, label=lab)
            axes[row, 2].semilogy(t, np.maximum(e.cum_relative_defect.abs(), FLOOR), color=col, lw=0.9, label=lab)
            ch = c.coupling
            rows.append({
                "set": set_name, "case": c.name, "label": lab, "status": c.status, "intervals": len(e),
                "t_end_s": float(t[-1]) if len(t) else np.nan,
                "median_interval_rel_defect": float(np.nanmedian(rel)),
                "max_interval_rel_defect": float(np.nanmax(rel)),
                "cum_defect_J": float(e.cum_defect_J.iloc[-1]),
                "cum_work_solid_J": float(e.cum_work_solid_J.iloc[-1]),
                "final_cum_relative_defect": float(e.cum_relative_defect.iloc[-1]),
                "mean_e_F": float(ch.force_transfer_relative_error.mean()) if ch is not None else np.nan,
                "mean_e_M": float(ch.moment_transfer_relative_error.mean()) if ch is not None else np.nan,
                "mean_cp_geometry_rel_rms": float(ch.cp_geometry_relative_rms_error.mean()) if ch is not None else np.nan,
                "mean_geometry_transfer_rel_error": float(ch.geometry_transfer_relative_error.mean()) if ch is not None else np.nan,
                "identity_metric": c.metadata.get("operator_adjointness_relative_error"),
                "rbf_radius_used": c.metadata.get("rbf_radius"),
            })
        axes[row, 0].set_ylabel(f"{set_name}\n" + r"$|W_f^k-W_s^k|/\max(|W_f^k|,|W_s^k|)$")
        axes[row, 1].set_ylabel(r"$\sum_k (W_f^k-W_s^k)$ [$\mu$J]")
        axes[row, 2].set_ylabel("cumulative relative defect\n" + r"$|\sum_k D^k| / \sum_k\sum_a|F_a||\Delta X_a|$")
        for ax in axes[row]:
            ax.set_xlabel("$t$ [s]")
        axes[row, 1].axhline(0.0, color="0.5", lw=0.5)
        axes[row, 0].legend(fontsize=5.5)
        tab = pd.DataFrame(rows)
        tab.to_csv(TAB / f"coupled_{set_name}.csv", index=False)
        lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
                 r"Loads / geometry & median $e_W^k$ & max $e_W^k$ & cumulative rel.\ defect & mean $e_F$ & mean $e_M$ & CP geom.\ rel.\ RMS \\",
                 r"\midrule"]
        for r in tab.itertuples():
            lines.append(f"{r.label} & {fmt(r.median_interval_rel_defect)} & {fmt(r.max_interval_rel_defect)} & "
                         f"{fmt(r.final_cum_relative_defect)} & {fmt(r.mean_e_F)} & {fmt(r.mean_e_M)} & {fmt(r.mean_cp_geometry_rel_rms)} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}", ""]
        (TAB / f"coupled_{set_name}.tex").write_text("\n".join(lines))
        out[set_name] = tab.to_dict(orient="records")
    fig.suptitle("Coupled runs: interface energy defect per interval (left), cumulative (centre), cumulative relative (right)",
                 fontsize=7, y=1.01)
    fig.tight_layout()
    vp.savefig(fig, FIG / "coupled_energy_defect")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", default="smoke,operators")
    a = ap.parse_args(argv)
    vp.set_style()
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    m, w, s, o, rep = load_operator()
    figs = [fig_rigid(m), fig_convergence(m, "matched"), fig_convergence(m, "nonmatching"), fig_tradeoff(m)]
    orders = observed_orders(m)
    orders_table(orders)
    t4 = table4(m, w)
    if s is not None:
        s.to_csv(TAB / "stencil_moments.csv", index=False)
    rig = m[(m.mode_class == "rigid") & (m.force == "random")]
    summary = {
        "replica_check": rep,
        "selfcheck_max": float(o[[c for c in o.columns if c.startswith("selfcheck_") and "adjoint" not in c]].max().max()),
        "rigid_max_e_W": {pair_label(f, g): float(rig[(rig.force_op == f) & (rig.geom_op == g)].e_W.max()) for f, g in PAIRS},
        # Corollary 1 needs a G that is exact on rigid motions: the RBF geometry.
        "corollary_max_rel_error": float(((rig.D_J - rig.corollary_D_pred_J).abs() / rig.W_ref_J)[rig.geom_op == "rbf"].max()),
        "identity_metric_max": float(m.e_W_identity_adjoint.max()),
        "mc_crm": o[["n_span", "family", "mc_crm_clamped_weight_fraction", "mc_crm_unloaded_node_fraction",
                     "mc_crm_max_abs_mixed_second_moment_m2"]].to_dict(orient="records"),
        "mc_crm_mixed": o[["n_span", "family"] + [c for c in o.columns if c.startswith("mcmix_")]].to_dict(orient="records"),
        "orders": orders[orders["mode"].isin(["bending", "twist_mid", "mms_target", "camber"])
                         & (orders.geom_op != "transpose")].to_dict(orient="records"),
        "table4": t4.to_dict(orient="records"),
        "coupled": coupled([x for x in a.sets.split(",") if x]),
    }
    (TAB / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("figures:", *[str(f) for f in figs], sep="\n  ")
    print(f"tables: {TAB}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

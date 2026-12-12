#!/usr/bin/env python3
"""Work-conservation study: figures and tables (paper Sec. 3.3-3.5, 4.1, Table 4).

Reads ``results/operator/`` (operator_verification.py) and the coupled cases in
``results/<set>/<case>/`` (run_study.py), and writes

* figures/rigid_mode_defect.pdf      (a) rigid-mode work defect per operator pair
* figures/deformation_convergence.pdf (b) e_W vs n_span, deformation modes, slope-2 triangles
* figures/accuracy_vs_conservation.pdf (c) geometry error vs work defect: separate G vs transpose
* figures/coupled_energy_defect.pdf  (d) coupled runs: per-interval and cumulative interface defect
* figures/force_consistency.pdf     (e) force-transfer MMS response error, aligned and cut meshes
* tables/wc_table1_conservation.tex  Table 1: conservation and actual work, Table 3 mesh
* tables/wc_table2_refinement.tex    Table 2: refinement evidence (matched / non-matching), mu/(ch)
* tables/wc_table3_coupled.tex       Table 3: coupled evidence (completed runs only)
* tables/wc_table4_consistency.tex   Table 4: force-transfer consistency (MMS), separate from conservation
* tables/observed_orders.csv, stencil_moments.csv, coupled_<set>.csv, summary.json (data behind the tables)

Every caption carries the git revision of the working tree and the baseline
configuration used. The retired Shepard filter is not evaluated.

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

FORCE_LABEL = {"crm": "CRM", "mc_crm": "MC-CRM", "mc_crm_mixed": r"MC-CRM+$\mu$", "rbf": "Wendland-C2 RBF",
               "rbf_p2": "Wendland-C2 RBF (P2 trace)",
               "line_mccrm": r"MC-CRM$_\ell$", "line_mccrm_p1": r"MC-CRM$_\ell$ (P1 vertex)"}
GEOM_LABEL = {"crm": "CRM", "rbf": "RBF", "rbf_p2": "RBF (P2 trace)", "trace": "P2 trace", "transpose": r"$T_F^{T}$"}
PAIRS = [("crm", "crm"), ("mc_crm", "crm"), ("mc_crm_mixed", "crm"), ("line_mccrm", "crm"), ("rbf", "rbf"),
         ("rbf", "crm"), ("crm", "transpose"), ("mc_crm", "transpose"),
         ("mc_crm_mixed", "transpose"), ("line_mccrm", "transpose"), ("rbf", "transpose")]
N_SEPARATE = 6   # pairs before the transpose ones
# Pairs compared in the paper tables (separate geometry map, as used by the solver).
TABLE_PAIRS = [("crm", "crm"), ("mc_crm", "crm"), ("mc_crm_mixed", "crm"), ("line_mccrm", "crm"), ("rbf", "crm"),
               ("line_mccrm", "rbf"), ("rbf", "rbf"), ("rbf_p2", "rbf_p2"), ("line_mccrm", "trace"), ("rbf", "trace")]
MMS = STUDY.parent / "mms" / "results"


def provenance():
    """Git revision (+dirty flag) and baseline config, for the captions."""
    import subprocess
    root = STUDY.parents[1]
    def git(*a):
        return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True).stdout.strip()
    rev = git("rev-parse", "--short", "HEAD") or "unknown"
    dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    return rf"git {rev}{'+' if dirty else ''}, baseline \texttt{{studies/common/baseline}}"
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
    return vp.save_diagnostic(fig, FIG / "rigid_mode_defect")


# --------------------------------------------------------------------------- (b)
def slope_triangle(ax, x0, y0, slope=2.0, factor=2.0, label="2"):
    x1 = x0 * factor
    y1 = y0 * factor ** (-slope)
    ax.plot([x0, x1, x1, x0], [y0, y0, y1, y0], color="0.3", lw=0.6)
    ax.text(x1 * 1.05, math.sqrt(y0 * y1), label, fontsize=6, va="center")


def fig_convergence(m, family="matched"):
    d = m[(m.force == "elliptic") & (m.family == family)]
    pairs = [("crm", "crm"), ("mc_crm", "crm"), ("mc_crm_mixed", "crm"), ("line_mccrm", "crm"), ("rbf", "rbf"), ("rbf", "crm")]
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
    return vp.save_diagnostic(fig, FIG / f"deformation_convergence_{family}")


# --------------------------------------------------------------------------- (c)
def fig_tradeoff(m):
    d = m[(m.force == "elliptic") & (m.family == "matched") & m["mode"].isin(["bending", "twist_mid", "mms_target"])]
    fig, ax = plt.subplots(figsize=(vp.SINGLE_COLUMN, 0.85 * vp.SINGLE_COLUMN))
    combos = [("mc_crm", "crm", "o"), ("mc_crm_mixed", "crm", "D"), ("line_mccrm", "crm", "v"), ("rbf", "rbf", "s"),
              ("crm", "crm", "^"), ("crm", "transpose", "^"), ("mc_crm", "transpose", "o"),
              ("mc_crm_mixed", "transpose", "D"), ("line_mccrm", "transpose", "v"), ("rbf", "transpose", "s")]
    for k, (f, g, mk) in enumerate(combos):
        s = d[(d.force_op == f) & (d.geom_op == g)]
        transpose = g == "transpose"
        x = s.transpose_geom_err_rel if transpose else s.geom_err_rel
        y = np.maximum(s.e_W, FLOOR)
        sizes = 4 + 10 * np.log2(s.n_span / 10.0)
        col = vp.PALETTE[{"mc_crm": 0, "rbf": 2, "crm": 1, "mc_crm_mixed": 3, "line_mccrm": 4}[f]]
        ax.scatter(np.maximum(x, FLOOR), y, s=sizes, marker=mk, facecolors="none" if transpose else col,
                   edgecolors=col, lw=0.7, label=pair_label(f, g))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"geometry error at $x_a$, $\|\delta\mathbf{x}-\delta\mathbf{u}(x_a)\|/\|\delta\mathbf{u}(x_a)\|$")
    ax.set_ylabel(r"work defect $e_W$")
    ax.set_ylim(FLOOR * 0.3, 3)
    ax.legend(fontsize=5.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_title("filled: separate $G$; open: transpose. Size $\\propto\\log n_\\mathrm{span}$;\nmodes: bending, twist, MMS target", fontsize=6)
    return vp.save_diagnostic(fig, FIG / "accuracy_vs_conservation")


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
        for (f, g) in list(dict.fromkeys(PAIRS + TABLE_PAIRS)):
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


def _tex_table(path, caption, label, colspec, header, body, note=None):
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\small",
             r"\resizebox{\textwidth}{!}{%",
             rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", header + r" \\", r"\midrule", *body,
             r"\bottomrule", r"\end{tabular}}"]
    if note:
        lines += [r"\par\smallskip", r"\footnotesize", note]
    lines += [r"\end{table}", ""]
    path.write_text("\n".join(lines))


def table1_conservation(m, w, fam="baseline", n=80):
    """Table 1: conservation and actual work on the Table 3 mesh (separate geometry map)."""
    d = m[(m.family == fam) & (m.n_span == n)]
    rows = []
    for (f, g) in TABLE_PAIRS:
        s = d[(d.force_op == f) & (d.geom_op == g)]
        if s.empty:
            continue
        we = w[(w.family == fam) & (w.n_span == n) & (w.force_op == f) & (w.force == "elliptic")]
        el, rnd = s[s.force == "elliptic"], s[s.force == "random"]
        tw = el[el["mode"] == "twist_mid"]
        rows.append({
            "force_op": f, "geom_op": g,
            "e_F": float(we.e_F.iloc[0]), "e_M": float(we.e_M.iloc[0]), "e_My": float(we.e_My_chord.iloc[0]),
            "e_W_rigid": float(rnd[rnd.mode_class == "rigid"].e_W.max()),
            "e_W_bend": float(el[el["mode"] == "bending"].e_W.iloc[0]),
            "e_W_twist": float(tw.e_W.iloc[0]),
            "geom_rms_twist_m": float(tw.geom_err_rms_m.iloc[0]) if "geom_err_rms_m" in tw else np.nan,
            "transpose_geom_rms_twist_m": float(tw.transpose_geom_err_rms_m.iloc[0]) if "transpose_geom_err_rms_m" in tw else np.nan,
            "identity_metric_max": float(s.e_W_identity_adjoint.max()),
        })
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "wc_table1_conservation.csv", index=False)
    body = [" & ".join([FORCE_LABEL[r.force_op], GEOM_LABEL[r.geom_op], fmt(r.e_F), fmt(r.e_M), fmt(r.e_My),
                        fmt(r.e_W_rigid), fmt(r.e_W_bend), fmt(r.e_W_twist), fmt(r.geom_rms_twist_m),
                        fmt(r.transpose_geom_rms_twist_m)]) + r" \\" for r in t.itertuples()]
    _tex_table(
        TAB / "wc_table1_conservation.tex",
        r"Conservation and actual interface work on the Table~3 discretisation ($n_\mathrm{span}=80$, $50\times150$ plate). "
        r"$e_F=\|\sum_i\mathbf f_i-\sum_a\mathbf F_a\|/\|\sum_a\mathbf F_a\|$; $e_M$: the same for the moment about the global origin; "
        r"$e_{M_y}$: pitching-moment residual about the root quarter chord over $|\sum_a F_{z,a}|\,c$ (elliptic load). "
        r"$e_W=|D|/\sum_a\|\mathbf F_a\|U_a$ with $D=\mathbf F^{T}(\mathsf G-T_F^{T})\delta\mathbf q$ the work defect of the geometry map the solver uses and "
        r"$U_a$ the largest displacement of panel $a$ (LE, TE, $x_a$); rigid: maximum over three translations and three infinitesimal rotations with random loads; "
        r"bending $w=0.05[(y/b)^2-(y/b)^3/3]$ and twist $w=-(x-c/2)\,0.05\sin(\pi y/2b)$ with the elliptic load (static operator tests, not structural solutions). "
        r"Geometry: RMS force-point displacement error [m] for the twist field, of $\mathsf G$ and of the transpose $T_F^{T}$. "
        r"MC-CRM$_\ell$: consistent line load on the quarter-chord segment, P2 trace. " + provenance() + ".",
        "tab:wc_conservation", "llcccccccc",
        r"Loads & Geometry & $e_F$ & $e_M$ & $e_{M_y}$ & $e_W^{\mathrm{rigid}}$ & $e_W^{\mathrm{bend}}$ & $e_W^{\mathrm{twist}}$ & RMS $\mathsf G$ [m] & RMS $T_F^{T}$ [m]",
        body,
        note=r"The former metric $(T_F^{T}\delta\mathbf q)^{T}\mathbf F-\delta\mathbf q^{T}T_F\mathbf F$ is omitted: it is an identity for every $T_F$. "
             r"Chordwise camber is omitted: with one aerodynamic chordwise panel it measures a geometry-model limit, not the operators.")
    return t


def table2_refinement(orders, stencils):
    """Table 2: refinement evidence, matched and non-matching meshes."""
    rows = []
    for fam in ("matched", "nonmatching"):
        for (f, g) in TABLE_PAIRS:
            rec = {"family": fam, "force_op": f, "geom_op": g}
            for mode in ("bending", "twist_mid"):
                o = orders[(orders.family == fam) & (orders.force_op == f) & (orders.geom_op == g) & (orders["mode"] == mode)]
                if o.empty:
                    continue
                o = o.iloc[0]
                rec[f"{mode}_e160"] = float(o.get("e_W_n160", np.nan))
                rec[f"{mode}_order"] = float(o.order_finest)
                # finest level actually computed (operator_verification skips rbf_p2 where it does not fit)
                rec["finest"] = max(int(k[len("e_W_n"):]) for k in o.index
                                    if k.startswith("e_W_n") and np.isfinite(o[k]))
            st = stencils[(stencils.family == fam) & (stencils.force_op == f)] if stencils is not None else pd.DataFrame()
            if not st.empty:
                last = st[st.n_span == st.n_span.max()].iloc[0]
                rec["finest"] = min(rec.get("finest", 10 ** 9), int(last.n_span))
                rec["mixed_moment_over_ch"] = float(last.max_mixed_moment_over_ch)
                rec["second_moment_x_over_c2"] = float(last.max_second_moment_x_over_c2)
            if len(rec) > 3:          # skip pairs without results (e.g. operator study not rerun)
                rows.append(rec)
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "wc_table2_refinement.csv", index=False)
    body = []
    partial = []
    for r in t.itertuples():
        fin = getattr(r, "finest", 160)
        dag = ""
        if np.isfinite(fin) and int(fin) < 160:
            dag = r"$^\dagger$"
            partial.append(int(fin))
        body.append(" & ".join([r.family.replace("nonmatching", "non-matching"), FORCE_LABEL[r.force_op] + dag, GEOM_LABEL[r.geom_op],
                                fmt(getattr(r, "bending_e160", np.nan)), f"{getattr(r, 'bending_order', np.nan):.2f}",
                                fmt(getattr(r, "twist_mid_e160", np.nan)), f"{getattr(r, 'twist_mid_order', np.nan):.2f}",
                                fmt(getattr(r, "mixed_moment_over_ch", np.nan)),
                                fmt(getattr(r, "second_moment_x_over_c2", np.nan))]) + r" \\")
    _tex_table(
        TAB / "wc_table2_refinement.tex",
        r"Refinement evidence for the work defect $e_W$ (elliptic load) at $n_\mathrm{span}=160$ and observed order between "
        r"$n_\mathrm{span}=80$ and $160$. Matched: $n_y=2n_\mathrm{span}$, $n_x=n_\mathrm{span}/4$; non-matching: "
        r"$n_y=\mathrm{round}(2.37\,n_\mathrm{span})$, $n_x=n_\mathrm{span}/4+1$. $\mu/(ch)=\max_a|\sum_i w_{ia}(x_i-x_a)(y_i-y_a)|/(c\,h)$ "
        r"(Proposition~2, hypothesis H4); $\sigma_x^2/c^2=\max_a\sum_i|w_{ia}|(x_i-x_a)^2/c^2$, the chordwise spread of the load stencil. "
        + (rf"$^\dagger$Not computed at $n_\mathrm{{span}}=160$ (the RBF on the P2 trace of that mesh, "
           rf"$\approx 6.3\times10^{{4}}$ source nodes, exceeds the memory of the verification machine); order between "
           rf"$n_\mathrm{{span}}={max(partial) // 2}$ and ${max(partial)}$, stencil moments at $n_\mathrm{{span}}={max(partial)}$. "
           if partial else "")
        + provenance() + ".",
        "tab:wc_refinement", "lllcccccc",
        r"Mesh & Loads & Geometry & $e_W^{\mathrm{bend}}$ & order & $e_W^{\mathrm{twist}}$ & order & $\mu/(ch)$ & $\sigma_x^2/c^2$",
        body)
    return t


def _mms_rows(path, key="e_response_w"):
    if not path.exists():
        return None
    d = pd.read_csv(path)
    hcol = "h_panel" if "h_panel" in d else "h"
    d = d.sort_values(hcol, ascending=False)
    e, h = d[key].to_numpy(float), d[hcol].to_numpy(float)
    p = vp.observed_order(h, e)
    return {"e_fine": float(e[-1]), "order_last": float(p[-1]) if len(p) else np.nan,
            "order_prev": float(p[-2]) if len(p) > 1 else np.nan, "n_levels": len(e)}


def table4_consistency():
    """Table 4: force-transfer consistency (MMS plate response), separate from conservation."""
    diag = MMS / "transfer_diagnostics" / "diag_force.csv"
    dd = pd.read_csv(diag) if diag.exists() else None
    ops = ["mc_crm", "mc_crm_mixed", "line_mccrm", "line_mccrm_p1", "rbf", "rbf_p2"]
    rows = []
    for op in ops:
        rec = {"force_op": op}
        std = _mms_rows(MMS / "transfer" / f"transfer_force_{op}.csv")
        if std:
            rec.update({f"std_{k}": v for k, v in std.items()})
        if dd is not None:
            for align in ("aligned", "cut"):
                s = dd[(dd["mode"] == op) & (dd.alignment == align)].sort_values("h", ascending=False)
                if len(s) >= 2:
                    for key in ("e_w", "e_theta"):
                        p = vp.observed_order(s.h.to_numpy(), s[key].to_numpy())
                        rec[f"{align}_{key}_fine"] = float(s[key].iloc[-1])
                        rec[f"{align}_{key}_order"] = float(p[-1])
                    rec[f"{align}_s2x"] = float(s.max_second_moment_x_over_c2.iloc[-1])
                    rec[f"{align}_n_fine"] = int(s.n_span.iloc[-1])
        if len(rec) > 1:              # skip operators without MMS results
            rows.append(rec)
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "wc_table4_consistency.csv", index=False)
    body = []
    for r in t.itertuples():
        g = lambda k: getattr(r, k, np.nan)
        body.append(" & ".join([FORCE_LABEL[r.force_op],
                                fmt(g("aligned_e_w_fine")), f"{g('aligned_e_w_order'):.2f}",
                                fmt(g("cut_e_w_fine")), f"{g('cut_e_w_order'):.2f}",
                                fmt(g("cut_e_theta_fine")), f"{g('cut_e_theta_order'):.2f}",
                                fmt(g("cut_s2x"))]) + r" \\")
    nfine = int(np.nanmax(t.filter(like="_n_fine").to_numpy(float))) if t.filter(like="_n_fine").size else 0
    _tex_table(
        TAB / "wc_table4_consistency.tex",
        r"Force-transfer consistency (method of manufactured solutions): relative $L^2$ error of the linear plate response to the "
        r"transferred panel resultants against the response to the continuum line load on $x=c/4$, at $n_\mathrm{span}="
        + str(nfine) + r"$, and observed order on the finest pair ($n_\mathrm{span}=8\to" + str(nfine) + r"$, plate $n_x=n_\mathrm{span}/2$, $n_y=2n_\mathrm{span}$ aligned; "
        r"$n_x=n_\mathrm{span}/2+1$, $n_y=\mathrm{round}(2.37\,n_\mathrm{span})$ cut, where $x=c/4$ and the panel edges cut cells). "
        r"Conservation of force and moment (Table~\ref{tab:wc_conservation}) does not imply consistency. "
        r"$\sigma_x^2/c^2$: chordwise spread of the load stencil at the finest level. " + provenance() + ".",
        "tab:wc_consistency", "lccccccc",
        r"Loads & $e_w$ aligned & order & $e_w$ cut & order & $e_\theta$ cut & order & $\sigma_x^2/c^2$",
        body)
    return t


def fig_consistency():
    diag = MMS / "transfer_diagnostics" / "diag_force.csv"
    if not diag.exists():
        return None
    dd = pd.read_csv(diag)
    fig, axes = plt.subplots(1, 2, figsize=(vp.DOUBLE_COLUMN, 0.36 * vp.DOUBLE_COLUMN), sharey=True)
    for ax, align in zip(axes, ("aligned", "cut")):
        for k, op in enumerate(["mc_crm", "mc_crm_mixed", "line_mccrm", "line_mccrm_p1", "rbf"]):
            s = dd[(dd["mode"] == op) & (dd.alignment == align)].sort_values("h")
            if s.empty:
                continue
            ax.loglog(s.n_span, s.e_w, marker=vp.MARKERS[k], color=vp.PALETTE[k], ms=3, label=FORCE_LABEL[op])
        n0 = float(dd.n_span.min())
        e0 = float(dd[(dd.alignment == align)].e_w.max())
        ax.loglog([n0, 8 * n0], [e0, e0 / 64.0], color="0.4", lw=0.6, ls="--", label="order 2")
        ax.set_title({"aligned": r"aligned: $x=c/4$ and panel edges are mesh lines",
                      "cut": r"cut: $x=c/4$ and panel edges cut cells"}[align], fontsize=7)
        ax.set_xlabel(r"$n_\mathrm{span}$")
        ns = sorted(dd.n_span.unique())
        ax.set_xticks(ns)
        ax.set_xticklabels([str(int(v)) for v in ns])
        ax.minorticks_off()
    axes[0].set_ylabel(r"plate-response error $\|w_h-w_c\|_{L^2}/\|w_c\|_{L^2}$")
    axes[0].legend(fontsize=6)
    return vp.save_diagnostic(fig, FIG / "force_consistency")


# --------------------------------------------------------------------------- (d) coupled
# Evaluation window of the coupled `operators` set [s] (cases.yaml: 0.5 s). Runs made with a
# longer total_time (the first two pairs ran 1.5 s) are cut to the same window so all pairs are
# compared over identical intervals.
COUPLED_WINDOW_S = {"operators": 0.5}


def coupled(sets):
    out = {}
    cases_all = []
    for set_name in sets:
        sd = STUDY / "results" / set_name
        if not sd.exists():
            continue
        # Table 3 of the section is generated only from completed coupled runs.
        cases = vp.load_set(sd, require_completed=True)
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
        win = COUPLED_WINDOW_S.get(set_name)
        for k, c in enumerate(cases):
            e = c.energy
            ch = c.coupling
            if win is not None:
                e = e[e.t_end_s <= win + 1e-9]
                if ch is not None and "fluid_time_s" in ch:
                    ch = ch[ch.fluid_time_s <= win + 1e-9]
            lab = c.manifest.get("notes", {}).get("label", c.name)
            t = e.t_end_s.values
            col, mk = vp.PALETTE[k % len(vp.PALETTE)], vp.MARKERS[k % len(vp.MARKERS)]
            rel = e.relative_defect if "relative_defect" in e else (e.work_defect_J.abs() / np.maximum(
                np.abs(e.work_fluid_J), np.abs(e.work_solid_J)))
            axes[row, 0].semilogy(t, np.maximum(rel, FLOOR), color=col, marker=mk, ms=2, lw=0.7, markevery=max(1, len(t) // 15), label=lab)
            axes[row, 1].plot(t, e.cum_defect_J * 1e6, color=col, lw=0.9, label=lab)
            axes[row, 2].semilogy(t, np.maximum(e.cum_relative_defect.abs(), FLOOR), color=col, lw=0.9, label=lab)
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
    # Section Table 3: the Table 3 discretisation ('operators') when complete, else the smoke set (stated).
    chosen = "operators" if "operators" in out else ("smoke" if "smoke" in out else None)
    if chosen is not None:
        tab = pd.DataFrame(out[chosen])
        body = [" & ".join([r.label.replace("mu", r"$\mu$").replace("line MC-CRM", r"MC-CRM$_\ell$"), str(r.intervals),
                            fmt(r.median_interval_rel_defect), fmt(r.max_interval_rel_defect),
                            fmt(r.final_cum_relative_defect), fmt(r.mean_e_F), fmt(r.mean_e_M),
                            fmt(r.mean_cp_geometry_rel_rms)]) + r" \\" for r in tab.itertuples()]
        n_int = int(tab.intervals.min()) if len(tab) else 0
        what = (rf"Table~3 discretisation, {n_int} intervals of $10^{{-3}}$\,s" if chosen == "operators" else
                r"SMOKE SET ONLY ($n_\mathrm{span}=16$, $8\times32$ plate, 40 intervals): replace by the \texttt{operators} set before publication")
        _tex_table(
            TAB / "wc_table3_coupled.tex",
            r"Coupled interface energy balance (" + what + r"). Per interval $k$: $W_f^k=\mathbf F^k\cdot(\mathbf X^{k+1}-\mathbf X^k)$ "
            r"(fluid force times the motion of its own force points), $W_s^k=\mathbf f^k\cdot(\mathbf q^k-\mathbf q^{k-1})$; "
            r"$e_W^k=|W_f^k-W_s^k|/\max(|W_f^k|,|W_s^k|)$ (not interchangeable with the static $e_W$ of Table~\ref{tab:wc_conservation}); "
            r"cumulative: $|\sum_k(W_f^k-W_s^k)|/\sum_k\sum_a|\mathbf F_a^k||\Delta\mathbf X_a^k|$; mean $e_F$, $e_M$ over the run; "
            r"CP geometry: relative RMS control-point displacement error. " + provenance() + ".",
            "tab:wc_coupled", "lccccccc",
            r"Loads / geometry & intervals & median $e_W^k$ & max $e_W^k$ & cumulative & mean $e_F$ & mean $e_M$ & CP geom.",
            body)
    fig.suptitle("Coupled runs: interface energy defect per interval (left), cumulative (centre), cumulative relative (right)",
                 fontsize=7, y=1.01)
    fig.tight_layout()
    vp.save_diagnostic(fig, FIG / "coupled_energy_defect")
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
    orders.to_csv(TAB / "observed_orders.csv", index=False)
    t1 = table1_conservation(m, w)
    t2 = table2_refinement(orders, s)
    t4 = table4_consistency()
    fc = fig_consistency()
    if fc is not None:
        figs.append(fc)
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
        "table1_conservation": t1.to_dict(orient="records"),
        "table2_refinement": t2.to_dict(orient="records"),
        "table4_consistency": t4.to_dict(orient="records"),
        "line_mccrm": o[["n_span", "family"] + [c for c in o.columns if c.startswith("line_")]].to_dict(orient="records"),
        "coupled": coupled([x for x in a.sets.split(",") if x]),
    }
    (TAB / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("figures:", *[str(f) for f in figs if f is not None] or ["(diagnostic figures off; set VARFLEXI_DIAGNOSTICS=1)"], sep="\n  ")
    print(f"tables: {TAB}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

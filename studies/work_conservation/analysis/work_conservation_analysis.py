#!/usr/bin/env python3
"""Work-conservation study: figures and tables (paper Sec. 3.3-3.5, 4.1).

Three operator pairs only (loads / geometry): CRM / CRM, RBF / RBF and the production
MC-CRM_l / CRM (``line_mccrm`` / ``crm``). Reads ``results/operator/``
(operator_verification.py) and the coupled cases ``results/<set>/<case>/`` (run_study.py),
and writes

* tables/wc_operator_conservation.{tex,csv}     force, moment and work defect of each pair,
                                                Table 3 discretisation (static operator test)
* tables/wc_work_defect_refinement.{tex,csv}    e_W and its observed order under refinement,
                                                matched and non-matching meshes
* tables/wc_force_transfer_consistency.{tex,csv} plate response to the transferred load vs the
                                                continuum line load (force-transfer MMS)
* tables/wc_coupled_energy_balance.tex          coupled runs: interface energy defect
* tables/coupled_<set>.csv                      data behind the coupled table (signed and
                                                absolute cumulative defect)
* tables/observed_orders.csv, stencil_moments.csv, summary.json
* figures/*.pdf (diagnostic, only with VARFLEXI_DIAGNOSTICS=1)

Captions carry no provenance; the git revision and baseline are recorded in summary.json.

Metric definitions (operator_verification.py): D = F.(G dq) - (T_F F).dq;
e_W = |D| / sum_a |F_a| U_a (U_a: panel displacement scale), e_W_paper =
|D| / max(|dW_f|, |dW_s|); e_F, e_M as paper Eqs. (47)-(49) (moment about the
global origin).

Usage (from the study folder):  python analysis/work_conservation_analysis.py [--sets operators]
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

FORCE_LABEL = {"crm": "CRM", "rbf": "Wendland-C2 RBF", "line_mccrm": r"MC-CRM$_\ell$"}
GEOM_LABEL = {"crm": "CRM", "rbf": "RBF"}
# The three operator pairs of the study (loads, geometry); every other operator is excluded.
PAIRS = [("crm", "crm"), ("rbf", "rbf"), ("line_mccrm", "crm")]
TABLE_PAIRS = PAIRS
FORCE_OPS = [f for f, _ in PAIRS]
MMS = STUDY.parent / "mms" / "results"
# Output names (descriptive; the paper copies them under table_wc_*).
T_CONSERVATION = "wc_operator_conservation"
T_REFINEMENT = "wc_work_defect_refinement"
T_CONSISTENCY = "wc_force_transfer_consistency"
T_COUPLED = "wc_coupled_energy_balance"


def provenance():
    """Git revision (+dirty flag) and baseline config, recorded in summary.json (not in captions)."""
    import subprocess
    root = STUDY.parents[1]
    def git(*a):
        return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True).stdout.strip()
    rev = git("rev-parse", "--short", "HEAD") or "unknown"
    dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    return {"git": f"{rev}{'+' if dirty else ''}", "baseline": "studies/common/baseline"}
RIGID = ["tx", "ty", "tz", "rx", "ry", "rz"]
RIGID_LABEL = {"tx": "$t_x$", "ty": "$t_y$", "tz": "$t_z$", "rx": r"$\theta_x$", "ry": r"$\theta_y$", "rz": r"$\theta_z$"}
DEFORM = ["bending", "twist_mid", "mms_target", "camber"]
PAIR_SET = set(PAIRS)


def keep_pairs(df, geom=True):
    """Rows of the three study pairs only (older result files may hold other operators)."""
    if geom and "geom_op" in df:
        return df[[(f, g) in PAIR_SET for f, g in zip(df.force_op, df.geom_op)]].copy()
    return df[df.force_op.isin(FORCE_OPS)].copy()
DEFORM_LABEL = {"bending": "spanwise bending", "twist_mid": "twist about mid-chord", "twist_bv": "twist about bound vortex",
                "mms_target": "MMS plate target", "camber": "chordwise camber", "affine": "affine", "random_smooth": "random smooth"}


def pair_label(f, g):
    return f"{FORCE_LABEL[f]} / {GEOM_LABEL[g]}"


def load_operator():
    if not (OP / "metrics.csv").exists():
        raise SystemExit(f"{OP}/metrics.csv missing: run ./run.sh operator first")
    m = keep_pairs(pd.read_csv(OP / "metrics.csv"))
    w = keep_pairs(pd.read_csv(OP / "wrench.csv"), geom=False)
    s = keep_pairs(pd.read_csv(OP / "stencil_moments.csv"), geom=False) if (OP / "stencil_moments.csv").exists() else None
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
    pairs = PAIRS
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
            "identity_metric_max": float(s.e_W_identity_adjoint.max()),
        })
    t = pd.DataFrame(rows)
    t.to_csv(TAB / f"{T_CONSERVATION}.csv", index=False)
    body = [" & ".join([FORCE_LABEL[r.force_op], GEOM_LABEL[r.geom_op], fmt(r.e_F), fmt(r.e_M), fmt(r.e_My),
                        fmt(r.e_W_rigid), fmt(r.e_W_bend), fmt(r.e_W_twist), fmt(r.geom_rms_twist_m)]) + r" \\"
            for r in t.itertuples()]
    _tex_table(
        TAB / f"{T_CONSERVATION}.tex",
        r"Conservation and actual interface work on the Table~3 discretisation ($n_\mathrm{span}=80$, $50\times150$ plate). "
        r"$e_F=\|\sum_i\mathbf f_i-\sum_a\mathbf F_a\|/\|\sum_a\mathbf F_a\|$; $e_M$: the same for the moment about the global origin; "
        r"$e_{M_y}$: pitching-moment residual about the root quarter chord over $|\sum_a F_{z,a}|\,c$ (elliptic load). "
        r"$e_W=|D|/\sum_a\|\mathbf F_a\|U_a$ with $D=\mathbf F^{T}(\mathsf G-T_F^{T})\delta\mathbf q$ the work defect of the geometry map the solver uses and "
        r"$U_a$ the largest displacement of panel $a$ (LE, TE, $x_a$); rigid: maximum over three translations and three infinitesimal rotations with random loads; "
        r"bending $w=0.05[(y/b)^2-(y/b)^3/3]$ and twist $w=-(x-c/2)\,0.05\sin(\pi y/2b)$ with the elliptic load (static operator tests, not structural solutions). "
        r"Geometry: RMS force-point displacement error [m] of $\mathsf G$ for the twist field. "
        r"MC-CRM$_\ell$: consistent line load on the quarter-chord segment, P2 trace.",
        "tab:wc_conservation", "llccccccc",
        r"Loads & Geometry & $e_F$ & $e_M$ & $e_{M_y}$ & $e_W^{\mathrm{rigid}}$ & $e_W^{\mathrm{bend}}$ & $e_W^{\mathrm{twist}}$ & RMS $\mathsf G$ [m]",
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
                # finest level actually computed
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
    t.to_csv(TAB / f"{T_REFINEMENT}.csv", index=False)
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
        TAB / f"{T_REFINEMENT}.tex",
        r"Refinement evidence for the work defect $e_W$ (elliptic load) at $n_\mathrm{span}=160$ and observed order between "
        r"$n_\mathrm{span}=80$ and $160$. Matched: $n_y=2n_\mathrm{span}$, $n_x=n_\mathrm{span}/4$; non-matching: "
        r"$n_y=\mathrm{round}(2.37\,n_\mathrm{span})$, $n_x=n_\mathrm{span}/4+1$. $\mu/(ch)=\max_a|\sum_i w_{ia}(x_i-x_a)(y_i-y_a)|/(c\,h)$ "
        r"(Proposition~2, hypothesis H4); $\sigma_x^2/c^2=\max_a\sum_i|w_{ia}|(x_i-x_a)^2/c^2$, the chordwise spread of the load stencil.",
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


def table_consistency():
    """Force-transfer consistency (MMS plate response), separate from conservation. Columns: the
    transfer MMS of studies/mms (all three load maps) and the aligned / cut-mesh diagnostic
    (MC-CRM_l and RBF; plain CRM is not part of that diagnostic)."""
    diag = MMS / "transfer_diagnostics" / "diag_force.csv"
    dd = pd.read_csv(diag) if diag.exists() else None
    rows = []
    for op in FORCE_OPS:
        rec = {"force_op": op}
        std = _mms_rows(MMS / "transfer" / f"transfer_force_{op}.csv")
        if std:
            rec.update({f"std_{k}": v for k, v in std.items()})
        if dd is not None:
            for align in ("aligned", "cut"):
                s_ = dd[(dd["mode"] == op) & (dd.alignment == align)].sort_values("h", ascending=False)
                if len(s_) >= 2:
                    for key in ("e_w", "e_theta"):
                        p = vp.observed_order(s_.h.to_numpy(), s_[key].to_numpy())
                        rec[f"{align}_{key}_fine"] = float(s_[key].iloc[-1])
                        rec[f"{align}_{key}_order"] = float(p[-1])
                    rec[f"{align}_n_fine"] = int(s_.n_span.iloc[-1])
        if len(rec) > 1:
            rows.append(rec)
    t = pd.DataFrame(rows)
    t.to_csv(TAB / f"{T_CONSISTENCY}.csv", index=False)
    g = lambda r, k: getattr(r, k, np.nan)  # noqa: E731
    o = lambda v: "--" if not np.isfinite(v) else f"{v:.2f}"  # noqa: E731
    body = [" & ".join([FORCE_LABEL[r.force_op], fmt(g(r, "std_e_fine")), o(g(r, "std_order_last")),
                        fmt(g(r, "aligned_e_w_fine")), o(g(r, "aligned_e_w_order")),
                        fmt(g(r, "cut_e_w_fine")), o(g(r, "cut_e_w_order"))]) + r" \\" for r in t.itertuples()]
    nfine = int(np.nanmax(t.filter(like="_n_fine").to_numpy(float))) if t.filter(like="_n_fine").size else 0
    _tex_table(
        TAB / f"{T_CONSISTENCY}.tex",
        r"Force-transfer consistency (method of manufactured solutions): relative $L^2$ error of the linear plate response "
        r"to the transferred panel resultants against the response to the continuum line load on $x=c/4$, on the finest "
        r"level, and observed order on the finest pair. MMS: the transfer study of Table~\ref{tab:mms_orders}; aligned: "
        r"$x=c/4$ and the panel edges are mesh lines; cut: they cut cells ($n_\mathrm{span}=8\to" + str(nfine) + r"$). "
        r"The aligned/cut diagnostic was run for MC-CRM$_\ell$ and RBF only. Conservation of force and moment "
        r"(Table~\ref{tab:wc_conservation}) does not imply consistency.",
        "tab:wc_consistency", "lcccccc",
        r"Loads & $e_w$ MMS & order & $e_w$ aligned & order & $e_w$ cut & order",
        body)
    return t


def fig_consistency():
    diag = MMS / "transfer_diagnostics" / "diag_force.csv"
    if not diag.exists():
        return None
    dd = pd.read_csv(diag)
    dd = dd[dd["mode"].isin(FORCE_OPS)]
    fig, axes = plt.subplots(1, 2, figsize=(vp.DOUBLE_COLUMN, 0.36 * vp.DOUBLE_COLUMN), sharey=True)
    for ax, align in zip(axes, ("aligned", "cut")):
        for k, op in enumerate(FORCE_OPS):
            s_ = dd[(dd["mode"] == op) & (dd.alignment == align)].sort_values("h")
            if s_.empty:
                continue
            ax.loglog(s_.n_span, s_.e_w, marker=vp.MARKERS[k], color=vp.PALETTE[k], ms=3, label=FORCE_LABEL[op])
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


# --------------------------------------------------------------------------- coupled
# Evaluation window of the coupled `operators` set [s] (cases.yaml: 0.5 s, 500 steps). A run with a
# longer total_time would be cut to this window so the three pairs are compared over identical intervals.
COUPLED_WINDOW_S = {"operators": 0.5}


def case_pair(c):
    """(loads, geometry) of a coupled case: from its notes, else from the case name (<loads>_<geometry>)."""
    n = c.manifest.get("notes", {}) or {}
    if n.get("force_op") and n.get("geom_op"):
        return n["force_op"], n["geom_op"]
    return {f"{f}_{g}": (f, g) for f, g in PAIRS}.get(c.name, (None, None))


def coupled(sets):
    out = {}
    cases_all = []
    for set_name in sets:
        sd = STUDY / "results" / set_name
        if not sd.exists():
            continue
        # The coupled table is generated only from completed coupled runs of the three pairs.
        cases = vp.load_set(sd, require_completed=True)
        cases = [c for c in cases if c.energy is not None and len(c.energy) > 0
                 and case_pair(c) in PAIR_SET]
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
            fop, gop = case_pair(c)
            lab = f"{FORCE_LABEL[fop]} / {GEOM_LABEL[gop]}"
            t = e.t_end_s.values
            col, mk = vp.PALETTE[k % len(vp.PALETTE)], vp.MARKERS[k % len(vp.MARKERS)]
            rel = e.relative_defect if "relative_defect" in e else (e.work_defect_J.abs() / np.maximum(
                np.abs(e.work_fluid_J), np.abs(e.work_solid_J)))
            # Cumulative defect over the window, normalised by the cumulative gross work
            # sum_k sum_a |F_a^k||dX_a^k|. Published: its magnitude; the signed value is kept in the CSV.
            cum_signed = e.cum_defect_J / np.maximum(e.cum_gross_work_J, 1e-300)
            axes[row, 0].semilogy(t, np.maximum(rel, FLOOR), color=col, marker=mk, ms=2, lw=0.7, markevery=max(1, len(t) // 15), label=lab)
            axes[row, 1].plot(t, e.cum_defect_J * 1e6, color=col, lw=0.9, label=lab)
            axes[row, 2].semilogy(t, np.maximum(cum_signed.abs(), FLOOR), color=col, lw=0.9, label=lab)
            rows.append({
                "set": set_name, "case": c.name, "label": lab, "force_op": fop, "geom_op": gop,
                "status": c.status, "intervals": len(e),
                "t_end_s": float(t[-1]) if len(t) else np.nan,
                "median_interval_rel_defect": float(np.nanmedian(rel)),
                "max_interval_rel_defect": float(np.nanmax(rel)),
                "cum_defect_J": float(e.cum_defect_J.iloc[-1]),
                "cum_gross_work_J": float(e.cum_gross_work_J.iloc[-1]),
                "cum_work_solid_J": float(e.cum_work_solid_J.iloc[-1]),
                "abs_cum_relative_defect": float(abs(cum_signed.iloc[-1])),
                "signed_cum_relative_defect": float(cum_signed.iloc[-1]),
                "mean_e_F": float(ch.force_transfer_relative_error.mean()) if ch is not None else np.nan,
                "mean_e_M": float(ch.moment_transfer_relative_error.mean()) if ch is not None else np.nan,
                "mean_cp_geometry_rel_rms": float(ch.cp_geometry_relative_rms_error.mean()) if ch is not None else np.nan,
                "mean_geometry_transfer_rel_error": float(ch.geometry_transfer_relative_error.mean()) if ch is not None else np.nan,
                "identity_metric": c.metadata.get("operator_adjointness_relative_error"),
                "rbf_radius_used": c.metadata.get("rbf_radius"),
            })
        axes[row, 0].set_ylabel(f"{set_name}\n" + r"$|W_f^k-W_s^k|/\max(|W_f^k|,|W_s^k|)$")
        axes[row, 1].set_ylabel(r"signed $\sum_k (W_f^k-W_s^k)$ [$\mu$J]")
        axes[row, 2].set_ylabel("cumulative relative defect\n" + r"$|\sum_k D^k| / \sum_k\sum_a|F_a||\Delta X_a|$")
        for ax in axes[row]:
            ax.set_xlabel("$t$ [s]")
        axes[row, 1].axhline(0.0, color="0.5", lw=0.5)
        axes[row, 0].legend(fontsize=5.5)
        tab = pd.DataFrame(rows)
        tab.to_csv(TAB / f"coupled_{set_name}.csv", index=False)
        out[set_name] = tab.to_dict(orient="records")
    # The coupled table: the Table 3 discretisation ('operators') when complete, else the smoke set (stated).
    chosen = "operators" if "operators" in out else ("smoke" if "smoke" in out else None)
    if chosen is not None:
        tab = pd.DataFrame(out[chosen])
        body = [" & ".join([r.label, str(r.intervals),
                            fmt(r.median_interval_rel_defect), fmt(r.max_interval_rel_defect),
                            fmt(r.abs_cum_relative_defect), fmt(r.mean_e_F), fmt(r.mean_e_M),
                            fmt(r.mean_cp_geometry_rel_rms)]) + r" \\" for r in tab.itertuples()]
        n_int = int(tab.intervals.min()) if len(tab) else 0
        what = (rf"Table~3 discretisation, {n_int} intervals of $10^{{-3}}$\,s" if chosen == "operators" else
                r"SMOKE SET ONLY ($n_\mathrm{span}=16$, $8\times32$ plate, 40 intervals): replace by the \texttt{operators} set before publication")
        _tex_table(
            TAB / f"{T_COUPLED}.tex",
            r"Coupled interface energy balance (" + what + r"). Per interval $k$: $W_f^k=\mathbf F^k\cdot(\mathbf X^{k+1}-\mathbf X^k)$ "
            r"(fluid force times the motion of its own force points), $W_s^k=\mathbf f^k\cdot(\mathbf q^k-\mathbf q^{k-1})$; "
            r"$e_W^k=|W_f^k-W_s^k|/\max(|W_f^k|,|W_s^k|)$ (not interchangeable with the static $e_W$ of Table~\ref{tab:wc_conservation}); "
            r"cumulative: $|\sum_k(W_f^k-W_s^k)|/\sum_k\sum_a|\mathbf F_a^k||\Delta\mathbf X_a^k|$; mean $e_F$, $e_M$ over the run; "
            r"CP geometry: relative RMS control-point displacement error.",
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
    ap.add_argument("--sets", default="operators")
    a = ap.parse_args(argv)
    vp.set_style()
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    m, w, s, o, rep = load_operator()
    figs = [fig_rigid(m), fig_convergence(m, "matched"), fig_convergence(m, "nonmatching")]
    orders = observed_orders(m)
    orders.to_csv(TAB / "observed_orders.csv", index=False)
    t1 = table1_conservation(m, w)
    t2 = table2_refinement(orders, s)
    t4 = table_consistency()
    fc = fig_consistency()
    if fc is not None:
        figs.append(fc)
    if s is not None:
        s.to_csv(TAB / "stencil_moments.csv", index=False)
    rig = m[(m.mode_class == "rigid") & (m.force == "random")]
    summary = {
        "provenance": provenance(),
        "pairs": [f"{f}/{g}" for f, g in PAIRS],
        "replica_check": rep,
        "selfcheck_max": float(o[[c for c in o.columns if c.startswith("selfcheck_") and "adjoint" not in c]].max().max()),
        "rigid_max_e_W": {pair_label(f, g): float(rig[(rig.force_op == f) & (rig.geom_op == g)].e_W.max()) for f, g in PAIRS},
        # Corollary 1 needs a G that is exact on rigid motions: the RBF geometry.
        "corollary_max_rel_error": float(((rig.D_J - rig.corollary_D_pred_J).abs() / rig.W_ref_J)[rig.geom_op == "rbf"].max()),
        "identity_metric_max": float(m.e_W_identity_adjoint.max()),
        "orders": orders[orders["mode"].isin(["bending", "twist_mid", "mms_target", "camber"])].to_dict(orient="records"),
        "operator_conservation": t1.to_dict(orient="records"),
        "work_defect_refinement": t2.to_dict(orient="records"),
        "force_transfer_consistency": t4.to_dict(orient="records"),
        "line_mccrm": o[["n_span", "family"] + [c for c in o.columns if c.startswith("line_")]].to_dict(orient="records"),
        "coupled": coupled([x for x in a.sets.split(",") if x]),
    }
    (TAB / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("figures:", *[str(f) for f in figs if f is not None] or ["(diagnostic figures off; set VARFLEXI_DIAGNOSTICS=1)"], sep="\n  ")
    print(f"tables: {TAB}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

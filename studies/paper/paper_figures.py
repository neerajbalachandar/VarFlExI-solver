"""Figures of the CMAME manuscript, drawn only from study result files.

Called from ``paper_results.py`` (the only script that writes paper figures). Each function returns
the PDF path, or ``None`` when an input is missing (the caller then logs a skip). Style rules (figure
instructions, Section 2): fixed colours in ``varflexi_post``, slope triangles, log2
refinement axes, one legend per figure or direct labels, panel letters inside the axes).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from matplotlib.lines import Line2D

import varflexi_post as vp

MM = vp.MM
W2 = vp.DOUBLE_COLUMN
W1 = vp.SINGLE_COLUMN
Q = vp.QUANTITY
OP = vp.OPERATOR


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _fig(nrows: int, ncols: int, height_mm: float, width: float = W2, **kw):
    fig, ax = plt.subplots(nrows, ncols, figsize=(width, height_mm * MM), layout="constrained", squeeze=False, **kw)
    return fig, ax


def _legend_top(fig, handles: list, labels: list[str], ncol: int | None = None) -> None:
    fig.legend(handles, labels, loc="outside upper center", ncol=ncol or len(labels), frameon=False,
               handlelength=2.2, columnspacing=1.3, borderaxespad=0.1)


def _h(**kw) -> Line2D:
    """Legend handle."""
    return Line2D([], [], **kw)


def _ok(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    return x[m], y[m]


def _plot(ax, x, y, **kw):
    x, y = _ok(x, y)
    if len(x):
        ax.plot(x, y, **kw)
    return x, y


def _decades(*arrays, pad: float = 0.25, top: float = 0.55) -> tuple[float, float]:
    v = np.concatenate([np.asarray(a, float) for a in arrays if a is not None and len(a)])
    v = v[np.isfinite(v) & (v > 0)]
    lo, hi = np.log10(v.min()) - pad, np.log10(v.max()) + max(pad, top)
    return 10 ** lo, 10 ** hi


def _spread(ys: list[float], gap_dec: float, lo: float, hi: float) -> list[float]:
    """Spread label positions (log10) so neighbours are at least gap_dec decades apart."""
    order = np.argsort(ys)
    y0 = np.log10(np.asarray(ys, float))[order]
    y = y0.copy()
    for i in range(1, len(y)):
        y[i] = max(y[i], y[i - 1] + gap_dec)
    y += np.mean(y0) - np.mean(y)              # keep the stack centred on the curves
    over = y[-1] - math.log10(hi) + 0.05 if len(y) else 0
    if over > 0:
        y -= over
        for i in range(len(y) - 2, -1, -1):
            y[i] = min(y[i], y[i + 1] - gap_dec)
    out = np.empty_like(y)
    out[order] = y
    return list(10 ** out)


def _end_labels(ax, items: list[tuple[float, float, str, str]], gap_dec: float = 0.3) -> None:
    """Direct labels at the right end of curves: items (x_end, y_end, text, colour)."""
    if not items:
        return
    lo, hi = ax.get_ylim()
    ys = _spread([it[1] for it in items], gap_dec, lo, hi)
    for (x, y0, text, col), y in zip(items, ys):
        ax.annotate(text, (x, y0), xytext=(x * 1.12, y), textcoords="data", ha="left", va="center", fontsize=7,
                    color=col, arrowprops=None)


def _tri(ax, x, y, p: float, fac: float = 0.4, below: bool = True) -> None:
    """Slope triangle under (fac < 1) or over (fac > 1) the finest pair of a curve."""
    x, y = _ok(x, y)
    if len(x) < 2:
        return
    o = np.argsort(x)
    x0, x1, y1 = x[o[0]], x[o[1]], y[o[1]]
    vp.slope_triangle(ax, x1, y1 * fac, p, below=below, width=math.log2(x1 / x0))
    lo, hi = ax.get_ylim()
    ylow, yhigh = y1 * fac / (x1 / x0) ** p, y1 * fac
    if ax.get_yscale() == "log":
        ax.set_ylim(min(lo, ylow / 2.2) if below else min(lo, ylow / 1.3), max(hi, yhigh * (1.3 if below else 2.2)))


def _relabel_x_extend(ax, factor: float) -> None:
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo, hi * factor)


# --------------------------------------------------------------------------
# Fig. 1: interface schematic, drawn from the production operators
# --------------------------------------------------------------------------
REPO = Path(__file__).resolve().parents[2]
IMPORT_ERROR = ""


def interface_operators(nx: int = 3, ny: int = 5, span: float = 2.0, chord: float = 1.0,
                        n_panels: int = 2) -> dict | None:
    """Production transfer operators (line_mccrm loads, CRM geometry; coupling/utils) on a small plate
    whose mesh does not match the aerodynamic panels (ny odd: the panel edge cuts cells; nx = 3: the
    force line x = c/4 cuts cells). Returns None when dolfin is not importable."""
    import sys
    for p in (str(REPO / "solid"), str(REPO)):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        from dolfin import Constant, set_log_level
        from utils import ReissnerMindlinModel, SolidDomain
        from coupling.utils.coupling_transfer import CouplingTransfer
    except Exception as exc:                           # noqa: BLE001  (no FEniCS in this kernel)
        global IMPORT_ERROR
        IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
        return None
    set_log_level(40)
    dom = SolidDomain(span=span, root_chord=chord, tip_chord=chord, thickness_ratio=0.05, leading_edge_sweep=0.0,
                      nx=nx, ny=ny, n_span_comm=n_panels, span_sampling_mode="midpoint")
    model = ReissnerMindlinModel(domain=dom, E=1e9, nu=0.3, rho_s=1000, eta_m=0, eta_k=0, kappa_shear=5 / 6,
                                 dt=Constant(1e-3))
    tr = CouplingTransfer(domain=dom, model=model, eta_span_comm=dom.eta_span_comm, eta_cp=0.75, eta_force=0.25,
                          force_transfer_mode="line_mccrm", displacement_transfer_mode="crm",
                          crm_moment_conservative=True, line_trace_degree=2, max_abs_force_component=None,
                          rbf_radius=0.5 * chord)
    verts = dom.mesh.coordinates()[:, :2].copy()
    return {
        "span": span, "chord": chord,
        "tris": verts[dom.mesh.cells()],
        "verts": verts,
        "trace": np.asarray(tr.load_coords)[:, :2],
        "W": tr.line_operator.W.toarray(),
        "force_pts": np.asarray(tr.force_targets)[:, :2],
        "cp": np.asarray(tr.cp_targets)[:, :2],
        "le": np.asarray(tr.le_targets)[:, :2],
        "te": np.asarray(tr.te_targets)[:, :2],
        "edges": tr.crm_backend.span_edges_from_stations() * span,
        "G_le": np.asarray(tr.geometry_crm_le), "G_le_len": np.asarray(tr.geometry_crm_le_lengths),
        "cg1": np.asarray(tr.crm_backend.force_dof_coords)[:, :2],
    }


def fig1_interface(save: Callable, ops: dict | None = None) -> Path | None:
    ops = ops or interface_operators()
    if ops is None:
        return None
    c, b = ops["chord"], ops["span"]
    tri, X, W = ops["tris"], ops["trace"], ops["W"]
    is_vert = np.array([np.min(np.linalg.norm(ops["verts"] - x, axis=1)) < 1e-10 for x in X])
    fig, ax = plt.subplots(1, 3, figsize=(W2, 52 * MM), layout="constrained",
                           gridspec_kw={"width_ratios": [1.0, 1.15, 0.85]})
    mesh_kw = dict(color="0.62", lw=0.45, zorder=1)
    aero = vp.C_SIM

    # (a) plan view (span to the right, leading edge on top)
    a = ax[0]
    for t in tri:
        p = np.vstack((t, t[:1]))
        a.plot(p[:, 1], p[:, 0], **mesh_kw)
    for y0, y1 in zip(ops["edges"][:-1], ops["edges"][1:]):
        a.add_patch(plt.Rectangle((y0, 0.0), y1 - y0, c, fill=False, ec=aero, ls=(0, (4, 2.5)), lw=0.9, zorder=3))
    a.plot([0, b], [0.25 * c, 0.25 * c], color=aero, lw=1.1, zorder=3)
    a.plot(X[is_vert, 1], X[is_vert, 0], "o", color="k", ms=2.6, zorder=4)
    a.plot(X[~is_vert, 1], X[~is_vert, 0], "o", mfc="white", mec="k", mew=0.6, ms=2.6, zorder=4)
    a.plot(ops["force_pts"][:, 1], ops["force_pts"][:, 0], "o", color=aero, ms=4.5, zorder=5)
    a.plot(ops["cp"][:, 1], ops["cp"][:, 0], "x", color=aero, ms=5, mew=1.2, zorder=5)
    st = np.vstack((ops["le"], ops["te"]))
    a.plot(st[:, 1], st[:, 0], "s", mfc="white", mec=aero, mew=1.0, ms=4.2, zorder=5)
    a.set_xlim(-0.05 * b, 1.05 * b)
    a.set_ylim(1.1 * c, -0.32 * c)
    a.set_yticks(np.linspace(0, c, 5))
    a.set_aspect("equal")
    a.set_xlabel(r"$y/c$")
    a.set_ylabel(r"$x/c$")

    # (b) load map T_F: oblique view, nodal loads of panel 1 for a unit vertical F_1
    o = ax[1]
    kx, ky = 0.55, 0.42

    def P(x, y, z=0.0):
        return y + kx * x, -ky * x + z

    for t in tri:
        p = np.vstack((t, t[:1]))
        o.plot(*P(p[:, 0], p[:, 1]), **mesh_kw)
    o.plot(*P(np.full(2, 0.25 * c), np.array([0.0, b])), color=aero, lw=1.1, zorder=3)
    for y0, y1 in zip(ops["edges"][:-1], ops["edges"][1:]):
        q = np.array([[0, y0], [c, y0], [c, y1], [0, y1], [0, y0]])
        o.plot(*P(q[:, 0], q[:, 1]), color=aero, ls=(0, (4, 2.5)), lw=0.9, zorder=3)
    L, mag = 0.75 * c, 4.0
    xa, ya = ops["force_pts"][0]
    o.annotate("", xy=P(xa, ya, L), xytext=P(xa, ya), zorder=6,
               arrowprops=dict(arrowstyle="-|>", color=aero, lw=1.4, mutation_scale=8, shrinkA=0, shrinkB=0))
    sx, sy = P(xa, ya, L)
    o.text(sx + 0.05, sy, r"$\mathbf{F}_1$", color=aero, fontsize=8, ha="left", va="center")
    for (x, y), w in zip(X, W[:, 0]):
        if abs(w) < 1e-12:
            continue
        o.annotate("", xy=P(x, y, mag * L * w), xytext=P(x, y), zorder=5,
                   arrowprops=dict(arrowstyle="-|>", color="k", lw=0.8, mutation_scale=5, shrinkA=0, shrinkB=0))
    xs = [P(0, 0)[0], P(c, b)[0]]
    o.set_xlim(min(xs) - 0.05, max(xs) + 0.05)
    o.set_ylim(-ky * c - 0.12, L + 0.35)
    o.set_aspect("equal")
    o.axis("off")
    o.text(0.98, 0.80, rf"nodal loads $W_{{i1}}\mathbf{{F}}_1$ (×{mag:g})", transform=o.transAxes, ha="right",
           va="top", fontsize=7)

    # (c) geometry map G on the leading edge for an illustrative CG1 field w = (y/b)^2
    g = ax[2]
    cg1 = ops["cg1"]
    on_le = np.abs(cg1[:, 0]) < 1e-10
    yv = np.sort(cg1[on_le, 1])
    w_nodes = (cg1[:, 1] / b) ** 2
    u = np.column_stack((np.zeros_like(w_nodes), np.zeros_like(w_nodes), w_nodes))
    u_le = (ops["G_le"].T @ u)[:, 2] / ops["G_le_len"]
    g.plot(yv / b, (yv / b) ** 2, **vp.style("k", "o", "-", ms=3.0, lw=0.9))
    for k, (y0, y1) in enumerate(zip(ops["edges"][:-1], ops["edges"][1:])):
        g.plot([y0 / b, y1 / b], [u_le[k]] * 2, color=aero, lw=1.6)
        g.axvline(y1 / b, color=aero, ls=(0, (4, 2.5)), lw=0.7) if k < len(u_le) - 1 else None
    g.plot(ops["le"][:, 1] / b, u_le, "s", mfc="white", mec=aero, mew=1.0, ms=4.2, zorder=5)
    g.set_xlim(-0.03, 1.03)
    g.set_ylim(-0.05, 1.15)
    g.set_xlabel(r"$y/b$ on the leading edge")
    g.set_ylabel(r"$w$ (illustrative)")
    vp.direct_label(g, 0.86, 0.86 ** 2, "plate trace", "k", dx_pt=-4, dy_pt=2, ha="right", va="bottom")
    vp.direct_label(g, 0.25, float(u_le[0]), r"$G\,u$", aero, dx_pt=0, dy_pt=3, ha="center", va="bottom")

    vp.panel_letter(a, "a", "meshes")
    vp.panel_letter(o, "b", r"load map $T_F$")
    vp.panel_letter(g, "c", r"geometry map $G$")
    _legend_top(fig, [_h(color="k", marker="o", ls="none", ms=3), _h(color="k", marker="o", mfc="white", ls="none", ms=3),
                      _h(color=aero, ls=(0, (4, 2.5)), lw=0.9), _h(color=aero, lw=1.1),
                      _h(color=aero, marker="o", ls="none", ms=4.5), _h(color=aero, marker="x", ls="none", ms=5),
                      _h(color=aero, marker="s", mfc="white", ls="none", ms=4.2)],
                ["P2 vertex", "P2 edge midpoint", "aerodynamic panel", r"force line $c/4$",
                 r"force point $\mathbf{x}_a$", r"control point $3c/4$", "LE/TE station"])
    return save(fig, "fig1_interface")


# --------------------------------------------------------------------------
# Fig. 2: one staggered step (time levels from coupling/varflexi.py, fluid/src/runtime_callback.jl,
# fluid/src/kinematic_hook.jl and solid/structural_solver.py)
# --------------------------------------------------------------------------
def fig2_time_step(solid_cfg: dict, save: Callable) -> Path | None:
    af = solid_cfg.get("alpha_f")
    lvl = solid_cfg.get("load_time_level", "extrapolated")
    if af is None:
        return None
    af = float(af)
    fig, ax = plt.subplots(figsize=(W2, 50 * MM), layout="constrained")
    ax.axis("off")
    dt = 4.0
    t = {"nm1": 0.0, "n": dt, "s": dt + (1 - af) * dt, "np1": 2 * dt}
    yF, yS = 1.0, 0.0
    aero, solid = vp.C_SIM, "k"
    for y, col, name in ((yF, aero, "rVPM"), (yS, solid, "plate")):
        ax.plot([-0.4, 2 * dt + 0.6], [y, y], color=col, lw=0.6, alpha=0.5)
        ax.text(-0.6, y, name, ha="right", va="center", fontsize=8, color=col)
    for k, lab in (("nm1", r"$t_{n-1}$"), ("n", r"$t_n$"), ("np1", r"$t_{n+1}$")):
        ax.plot([t[k]] * 2, [yS - 0.42, yF + 0.12], color="0.75", lw=0.5, ls=":", zorder=0)
        ax.text(t[k], yS - 0.48, lab, ha="center", va="top", fontsize=8)
    ax.text(t["s"], yS - 0.48, r"$t_{n+1-\alpha_f}$", ha="center", va="top", fontsize=8)
    ax.plot([t["s"]] * 2, [yS - 0.42, yS], color="0.75", lw=0.5, ls=":", zorder=0)
    # fluid lane
    ax.annotate("", xy=(t["n"] - 0.08, yF + 0.16), xytext=(t["nm1"] + 0.08, yF + 0.16),
                arrowprops=dict(arrowstyle="-|>", color=aero, lw=0.9, mutation_scale=7))
    ax.text(0.5 * (t["nm1"] + t["n"]), yF + 0.22, r"particles advanced, wing at $\mathbf{X}^{n-1}$", ha="center",
            va="bottom", fontsize=7, color=aero)
    ax.plot(t["n"], yF, "o", color=aero, ms=6, zorder=5)
    ax.text(t["n"] + 0.15, yF + 0.16, r"wing moved to $\mathbf{X}^{n}$, $\Gamma^n$, $\mathbf{F}^n$", ha="left",
            va="bottom", fontsize=7, color=aero)
    ax.plot(t["np1"], yF, "o", mfc="white", mec=aero, ms=6, zorder=5)
    # solid lane
    ax.plot(t["n"], yS, "s", color=solid, ms=5.5, zorder=5)
    ax.text(t["n"] - 0.15, yS + 0.1, r"$\mathbf{q}^n$", ha="right", va="bottom", fontsize=8)
    ax.annotate("", xy=(t["np1"] - 0.08, yS - 0.16), xytext=(t["n"] + 0.08, yS - 0.16),
                arrowprops=dict(arrowstyle="-|>", color=solid, lw=0.9, mutation_scale=7))
    ax.text(t["np1"] - 0.1, yS - 0.2, r"generalized-$\alpha$ step", ha="right", va="top", fontsize=7)
    ax.plot(t["s"], yS, "D", color=solid, ms=4.5, zorder=5)
    ax.plot(t["np1"], yS, "s", color=solid, ms=5.5, zorder=5)
    ax.text(t["np1"] + 0.15, yS + 0.1, r"$\mathbf{q}^{n+1}$", ha="left", va="bottom", fontsize=8)
    # exchanges
    arr = dict(arrowstyle="-|>", lw=1.0, mutation_scale=8, shrinkA=4, shrinkB=4)
    ax.annotate("", xy=(t["n"], yF), xytext=(t["n"], yS), arrowprops=dict(color=solid, **arr))
    ax.text(t["n"] - 0.12, 0.5, r"$\mathbf{X}^n=\mathbf{X}^0+G\,\mathbf{q}^n$", ha="right", va="center", fontsize=7.5)
    ax.annotate("", xy=(t["s"], yS), xytext=(t["n"], yF), arrowprops=dict(color=aero, **arr))
    load = (r"$\mathbf{f}=T_F[\mathbf{F}^n+(1-\alpha_f)(\mathbf{F}^n-\mathbf{F}^{n-1})]$" if lvl == "extrapolated"
            else r"$\mathbf{f}=T_F\,\mathbf{F}^n$")
    ax.text(0.5 * (t["n"] + t["s"]) + 0.25, 0.5, load, ha="left", va="center", fontsize=7.5, color=aero)
    ax.annotate("", xy=(t["np1"], yF), xytext=(t["np1"], yS),
                arrowprops=dict(color=solid, ls=(0, (3, 2)), **arr))
    ax.set_xlim(-2.2, 2 * dt + 1.4)
    ax.set_ylim(yS - 0.72, yF + 0.45)
    return save(fig, "fig2_time_step")


# --------------------------------------------------------------------------
# Fig. 3: work conservation of the transfer operators (non-matching meshes)
# --------------------------------------------------------------------------
# The three operator pairs of the work-conservation study (loads, geometry); nothing else is plotted.
FIG3_PAIRS = (("crm", "crm"), ("line_mccrm", "crm"), ("rbf", "rbf"))
FIG3_OPS = tuple(f for f, _ in FIG3_PAIRS)


def fig3_work_conservation(metrics_csv: Path, transfer_dir: Path, save: Callable) -> Path | None:
    if not metrics_csv.exists():
        return None
    m = pd.read_csv(metrics_csv)
    d = m[(m.family == "nonmatching") & (m.force == "elliptic")]
    d = d[[(f, g) in FIG3_PAIRS for f, g in zip(d.force_op, d.geom_op)]]
    if d.empty:
        return None
    fig, ax = _fig(1, 3, 58)
    n0 = float(d.n_span.min())
    for a, mode, ylab in ((ax[0, 0], "twist_mid", r"twist work defect $e_W^\mathrm{twist}$"),
                          (ax[0, 1], "bending", r"bending work defect $e_W^\mathrm{bend}$")):
        ys = []
        for op in FIG3_OPS:
            s = d[(d.force_op == op) & (d["mode"] == mode)].sort_values("n_span")
            if len(s) < 2:
                continue
            st = OP[op]
            x, y = _plot(a, n0 / s.n_span.to_numpy(float), s.e_W, **vp.style(st["color"], st["marker"], st["ls"],
                                                                             st["filled"]))
            ys.append(y)
            if op == "crm" and mode == "twist_mid":
                vp.direct_label(a, x[len(x) // 2], y[len(y) // 2], "no convergence", st["color"], dx_pt=0, dy_pt=-6,
                                ha="center", va="top")
        vp.log_y(a, *_decades(*ys, pad=0.3))
        vp.refinement_axis(a, n0 / d.n_span.unique())
        a.set_ylabel(ylab)
        a.set_xlabel(r"panel width $h/h_0$")
        s = d[(d.force_op == "line_mccrm") & (d["mode"] == mode)].sort_values("n_span")
        _tri(a, n0 / s.n_span.to_numpy(float), s.e_W, 2, 0.35)
    # (c) force-transfer MMS: plate response to the transferred load
    a = ax[0, 2]
    ys, hs = [], []
    for op in FIG3_OPS:
        p = transfer_dir / f"transfer_force_{op}.csv"
        if not p.exists():
            continue
        t = pd.read_csv(p).sort_values("h_panel", ascending=False)
        st = OP[op]
        x, y = _plot(a, t.h_panel / t.h_panel.max(), t.e_response_w,
                     **vp.style(st["color"], st["marker"], st["ls"], st["filled"]))
        ys.append(y)
        hs.append(x)
    if not ys:
        plt.close(fig)
        return None
    vp.log_y(a, *_decades(*ys, pad=0.3))
    vp.refinement_axis(a, np.concatenate(hs))
    a.set_ylabel(r"plate response error $e_w$")
    a.set_xlabel(r"panel width $h/h_0$")
    t = pd.read_csv(transfer_dir / "transfer_force_line_mccrm.csv").sort_values("h_panel")
    _tri(a, t.h_panel / t.h_panel.max(), t.e_response_w, 2, 0.35)
    for a, l in zip(ax[0], "abc"):
        vp.panel_letter(a, l)
    _legend_top(fig, [_h(**vp.style(OP[o]["color"], OP[o]["marker"], OP[o]["ls"], OP[o]["filled"])) for o in FIG3_OPS],
                [f"{OP[f]['label']} / {OP[g]['label']}" for f, g in FIG3_PAIRS])
    return save(fig, "fig3_work_conservation")


# --------------------------------------------------------------------------
# Fig. 4: MMS of the separate components
# --------------------------------------------------------------------------
def _read(p: Path) -> pd.DataFrame | None:
    return pd.read_csv(p) if p.exists() else None


def fig4_mms_components(res: Path, save: Callable) -> Path | None:
    S = res / "structural"
    sp, spf = _read(S / "structural_spatial.csv"), _read(S / "structural_spatial_finite.csv")
    tm = _read(S / "structural_temporal_production_alpha.csv")
    tmf = _read(S / "structural_temporal_finite_production_alpha_selfconvergence.csv")
    sc = _read(S / "scalar_genalpha_production.csv")
    vs = _read(res / "vpm" / "vpm_spatial.csv")
    T = res / "transfer"
    if sp is None or tm is None or vs is None or not (T / "transfer_force_line_mccrm.csv").exists():
        return None
    fig, ax = _fig(1, 4, 62)
    # (a) plate, space: L2 of w, theta_y, u0 and H1 of w; filled small, open finite rotations
    a = ax[0, 0]
    ys, xs = [], []
    for df, filled in ((sp, True), (spf, False)):
        if df is None:
            continue
        x = df.h_span / df.h_span.max()
        cols = (("e_w", "w", "-"), ("e_theta_y", "theta", "-"), ("e_u", "u0", "-"), ("e_w_h1", "w", "--"))
        for col, q, ls in (cols if filled else cols[:2]):
            xx, yy = _plot(a, x, df[col], **vp.style(Q[q]["color"], Q[q]["marker"], ls, filled))
            ys.append(yy)
            xs.append(xx)
    vp.log_y(a, *_decades(*ys, pad=0.3))
    vp.refinement_axis(a, np.concatenate(xs))
    _tri(a, sp.h_span / sp.h_span.max(), sp.e_u, 3, 0.12)
    _tri(a, sp.h_span / sp.h_span.max(), sp.e_w_h1, 2, 2.5, below=False)
    a.set_xlabel(r"$h/h_0$")
    a.set_ylabel("relative error")
    # (b) plate, time (u0 left out: error floor on the finest level)
    a = ax[0, 1]
    ys, xs = [], []
    if sc is not None:
        xx, yy = _plot(a, sc.dt / sc.dt.max(), sc.rel_err, **vp.style(Q["scalar"]["color"], Q["scalar"]["marker"]))
        ys.append(yy)
        xs.append(xx)
    for df, cw, ct, filled in ((tm, "e_w", "e_theta_y", True), (tmf, "d_w", "d_theta_y", False)):
        if df is None:
            continue
        x = df.dt / df.dt.max()
        for col, q in ((cw, "w"), (ct, "theta")):
            xx, yy = _plot(a, x, df[col], **vp.style(Q[q]["color"], Q[q]["marker"], "-", filled))
            ys.append(yy)
            xs.append(xx)
    vp.log_y(a, *_decades(*ys, pad=0.3))
    vp.refinement_axis(a, np.concatenate(xs))
    _tri(a, tm.dt / tm.dt.max(), tm.e_w, 2, 0.35)
    a.set_xlabel(r"$\Delta t/\Delta t_0$")
    # (c) transfer: load map (solid, response e_w) and geometry map (dashed, LE displacement)
    a = ax[0, 2]
    ys, xs = [], []
    for op in ("line_mccrm", "rbf", "crm"):
        t = _read(T / f"transfer_force_{op}.csv")
        if t is None:
            continue
        st = OP[op]
        xx, yy = _plot(a, t.h_panel / t.h_panel.max(), t.e_response_w, **vp.style(st["color"], st["marker"], "-"))
        ys.append(yy)
        xs.append(xx)
    for op in ("rbf", "crm"):
        t = _read(T / f"transfer_displacement_{op}.csv")
        if t is None:
            continue
        st = OP[op]
        xx, yy = _plot(a, t.h_panel / t.h_panel.max(), t.e_le, **vp.style(st["color"], st["marker"], "--", False))
        ys.append(yy)
        xs.append(xx)
    vp.log_y(a, *_decades(*ys, pad=0.3))
    vp.refinement_axis(a, np.concatenate(xs))
    t = _read(T / "transfer_force_crm.csv")
    _tri(a, t.h_panel / t.h_panel.max(), t.e_response_w, 2, 2.2, below=False)
    t = _read(T / "transfer_displacement_rbf.csv")
    if t is not None:
        _tri(a, t.h_panel / t.h_panel.max(), t.e_le, 3, 0.3)
    a.set_xlabel(r"panel width $h/h_0$")
    # (d) free-space rVPM, space
    a = ax[0, 3]
    x = vs.h / vs.h.max()
    ys = []
    for col, q in (("e_u", "velocity"), ("e_omega", "vorticity")):
        _, yy = _plot(a, x, vs[col], **vp.style(Q[q]["color"], Q[q]["marker"]))
        ys.append(yy)
    vp.log_y(a, *_decades(*ys, pad=0.25))
    vp.refinement_axis(a, x)
    _tri(a, x, vs.e_u, 1.5, 0.55)
    a.set_xlabel(r"particle spacing $\ell_p/\ell_{p,0}$")
    for a, l in zip(ax[0], "abcd"):
        vp.panel_letter(a, l)
    hs = [_h(**vp.style(Q["w"]["color"], Q["w"]["marker"])), _h(**vp.style(Q["w"]["color"], Q["w"]["marker"], "--")),
          _h(**vp.style(Q["theta"]["color"], Q["theta"]["marker"])), _h(**vp.style(Q["u0"]["color"], Q["u0"]["marker"])),
          _h(**vp.style(Q["scalar"]["color"], Q["scalar"]["marker"])),
          _h(**vp.style("k", "o", "none")), _h(**vp.style("k", "o", "none", False)),
          _h(**vp.style(OP["line_mccrm"]["color"], OP["line_mccrm"]["marker"])),
          _h(**vp.style(OP["rbf"]["color"], OP["rbf"]["marker"])), _h(**vp.style(OP["crm"]["color"], OP["crm"]["marker"])),
          _h(**vp.style("0.3", None, "-")), _h(**vp.style("0.3", None, "--")),
          _h(**vp.style(Q["velocity"]["color"], Q["velocity"]["marker"])),
          _h(**vp.style(Q["vorticity"]["color"], Q["vorticity"]["marker"]))]
    labs = [r"$w$, $L^2$", r"$w$, $H^1$", r"$\theta_y$", r"$u_0$", r"scalar gen.-$\alpha$", "small rotation",
            "finite rotation", r"MC-CRM$_\ell$", "RBF", "CRM", "load", "geometry", r"$u$", r"$\omega$"]
    _legend_top(fig, hs, labs, ncol=7)
    return save(fig, "fig4_mms_components")


# --------------------------------------------------------------------------
# Fig. 5: coupled MMS with both controls
# --------------------------------------------------------------------------
def coupled_frame(base: Path, variant: str) -> pd.DataFrame | None:
    recs = []
    for d in sorted((base / "coupled" / variant).glob("level_*"), key=lambda p: int(p.name.split("_")[1])):
        f = d / "case_errors.json"
        if f.exists():
            e = json.loads(f.read_text())
            recs.append({"r": e["level"]["r"], **e["final"]})
    return pd.DataFrame(recs) if recs else None


def fig5_mms_coupled(res: Path, save: Callable) -> Path | None:
    prod = res / "line_mccrm"
    tw, pr = coupled_frame(prod, "two_way"), coupled_frame(prod, "prescribed_structure")
    ng, fn = coupled_frame(res, "bc_without_surface_velocity"), coupled_frame(res, "two_way_finite")
    if tw is None or len(tw) < 2:
        return None
    fig, ax = _fig(1, 3, 64, sharey=True)
    allv = []

    def ln(a, df, col, q, ls="-", filled=True, color=None, marker=None, label=None, items=None):
        if df is None or col not in df:
            return
        x, y = _plot(a, 1.0 / df.r, df[col], **vp.style(color or Q[q]["color"], marker or Q[q]["marker"], ls, filled))
        allv.append(y)
        if items is not None and label and len(x):
            i = int(np.argmax(x))
            items.append((x[i], y[i], label, color or Q[q]["color"]))

    it_a, it_b, it_c = [], [], []
    a = ax[0, 0]
    ln(a, tw, "e_gamma", "gamma", label=r"$\Gamma$", items=it_a)
    ln(a, pr, "e_gamma", "gamma", "--", False, label=r"$\Gamma$ prescribed", items=it_a)
    ln(a, ng, "e_gamma", "gamma", ":", False, color=vp.C_CTRL, marker="o", label=r"$\Gamma$ neg. control",
       items=it_a)
    ln(a, tw, "e_force", "force", label=r"$F$", items=it_a)
    ln(a, tw, "e_cp_geometry", "cp_geom", label="CP geom.", items=it_a)
    a = ax[0, 1]
    for col, q, lab in (("solid_e_w", "w", r"$w$"), ("solid_e_theta_y", "theta", r"$\theta_y$"),
                        ("solid_e_u", "u0", r"$u_0$")):
        ln(a, tw, col, q, label=lab, items=it_b)
        ln(a, fn, col, q, "--", False)
    a = ax[0, 2]
    ln(a, tw, "e_vvpm_cp", "velocity", label=r"$u$ at CPs", items=it_c)
    ln(a, tw, "e_grid_u_ring", "velocity", "--", False, label=r"$u$, grid", items=it_c)
    ln(a, tw, "e_grid_omega", "vorticity", label=r"$\omega$, grid", items=it_c)
    lo, hi = _decades(*allv, pad=0.3)
    vp.log_y(ax[0, 0], lo, hi)
    levels = 1.0 / tw.r.to_numpy(float)
    for a in ax[0]:
        vp.refinement_axis(a, levels)
        _relabel_x_extend(a, 3.6)
        a.set_xlabel(r"$1/r$")
    ax[0, 0].set_ylabel("relative error")
    for a, items in zip(ax[0], (it_a, it_b, it_c)):
        _end_labels(a, items)
    # slope triangles at the finest pair
    _tri(ax[0, 0], 1.0 / tw.r, tw.e_cp_geometry, 2, 0.3)
    # slope 1 in the free area under the coarsest points
    for a in ax[0]:
        ymin = min(float(np.nanmin(l.get_ydata()[np.isclose(l.get_xdata(), 1.0)]))
                   for l in a.get_lines() if np.isclose(l.get_xdata(), 1.0).any() and len(l.get_xdata()) > 2)
        vp.slope_triangle(a, 1.0, ymin * 0.12, 1, below=True, width=1.0)
    for a, l in zip(ax[0], "abc"):
        vp.panel_letter(a, l)
    if fn is not None:
        _legend_top(fig, [_h(**vp.style("k", "o")), _h(**vp.style("k", "o", "--", False))],
                    ["small-rotation plate", "finite-rotation plate"])
    return save(fig, "fig5_mms_coupled")


# --------------------------------------------------------------------------
# Figs. 6 and 7: Heathcote validation
# --------------------------------------------------------------------------
PLATE_TITLE = {"flexible": "flexible", "inflexible": "inflexible"}


def fig6_heathcote_history(ha, results, exp, save: Callable) -> Path | None:
    cases = {p: ha.primary(results, p, 1.82) for p in ("flexible", "inflexible")}
    if not all(cases.values()):
        return None
    fig, ax = _fig(1, 2, 58, sharey=True)
    for a, (plate, l) in zip(ax[0], (("flexible", "a"), ("inflexible", "b"))):
        r = cases[plate][0]
        tr = r.trace
        a.plot(tr["tau"], tr["root"], color="k", lw=0.6, ls=(0, (4, 2.5)))
        a.plot(tr["tau"], tr["tip"], color=vp.C_SIM, lw=1.1)
        e = exp.get(plate, {})
        if "fig4" in e:
            a.plot(e["fig4"][:, 0], e["fig4"][:, 1], ls="none", marker="o", ms=3.4, mfc="none", mec=vp.C_EXP, mew=0.7)
        a.set_xlim(0, 2)
        a.xaxis.set_major_locator(mt.MultipleLocator(0.5))
        a.set_xlabel(r"$t/T$")
        vp.panel_letter(a, l, PLATE_TITLE[plate])
        a.label_outer()
    ax[0, 0].set_ylabel(r"$s/a_\mathrm{root}$")
    lo, hi = ax[0, 0].get_ylim()
    ax[0, 0].set_ylim(lo, hi + 0.18 * (hi - lo))
    _legend_top(fig, [_h(color="k", lw=0.6, ls=(0, (4, 2.5))), _h(color=vp.C_SIM, lw=1.1),
                      _h(ls="none", marker="o", ms=3.4, mfc="none", mec="k", mew=0.7)],
                ["root (prescribed)", "tip, VarFlExI", "tip, Heathcote et al. (2008)"])
    return save(fig, "fig6_heathcote_history")


def fig7_heathcote_sweep(ha, results, exp, save: Callable) -> Path | None:
    rs = {p: ha.primary(results, p) for p in ("flexible", "inflexible")}
    if sum(len(v) for v in rs.values()) < 3:
        return None
    fig, ax = _fig(2, 2, 105, sharex=True)
    for j, plate in enumerate(("flexible", "inflexible")):
        e = exp.get(plate, {})
        for i, (qty, key, ylab) in enumerate((("R", "fig5a", r"$a_\mathrm{tip}/a_\mathrm{root}$"),
                                              ("lag_deg", "fig5b", r"tip phase lag [deg]"))):
            a = ax[i, j]
            if key in e:
                a.plot(e[key][:, 0], e[key][:, 1], ls="none", marker="o", ms=3.4, mfc="none", mec=vp.C_EXP, mew=0.7)
            if rs[plate]:
                a.plot([r["kG"] for r in rs[plate]], [r[qty] for r in rs[plate]], **vp.style(vp.C_SIM, "s"))
            a.set_xlim(0.2, 2.0)
            a.xaxis.set_major_locator(mt.MultipleLocator(0.4))
            if j == 0:
                a.set_ylabel(ylab)
            if i == 1:
                a.set_xlabel(r"$k_G$")
            vp.panel_letter(a, "abcd"[2 * i + j], PLATE_TITLE[plate] if i == 0 else None)
    _legend_top(fig, [_h(**vp.style(vp.C_SIM, "s")), _h(ls="none", marker="o", ms=3.4, mfc="none", mec="k", mew=0.7)],
                ["VarFlExI", "Heathcote et al. (2008)"])
    return save(fig, "fig7_heathcote_sweep")


# --------------------------------------------------------------------------
# Fig. 8: static aeroelastic divergence
# --------------------------------------------------------------------------
def fig8_divergence(fa, cases, t: pd.DataFrame, pk: dict | None, roots: pd.DataFrame | None, save: Callable,
                    u_max_plot: float = 26.0) -> Path | None:
    if t is None or t.empty or "twist_static" not in t:
        return None
    conv = t[t.regime == "converged"].sort_values("U_m_s")
    div = t[t.regime == "divergent"].sort_values("U_m_s")
    UD = pk["U_divergence_m_s"] if pk else None
    fig, ax = _fig(1, 3, 58)
    # (a) V-f diagram
    a = ax[0, 0]
    if roots is not None and pk:
        kinds = pk["mode_kind"]
        tors = next(i for i, k in enumerate(kinds) if k == "torsion")
        for m, ls, lab in ((0, "--", "p-k, 1st bending"), (tors, "-", "p-k, torsion")):
            g = roots[(roots["mode"] == m) & (roots.U_m_s <= u_max_plot)].sort_values("U_m_s")
            a.plot(g.U_m_s, g.f_hz, color=vp.C_REF, ls=ls, lw=0.9)
    a.plot(conv.U_m_s, conv.twist_f_hz, **vp.style(vp.C_SIM, "o", "none"))
    a.set_ylabel(r"torsion frequency $f$ [Hz]")
    # (b) static tip twist
    b = ax[0, 1]
    b.plot(conv.U_m_s, conv.twist_static, **vp.style(vp.C_SIM, "o", "-"))
    top = 1.9 * float(conv.twist_static.max())
    b.set_ylim(0, top)
    for U in div.U_m_s:
        b.annotate("", xy=(U, 0.97 * top), xytext=(U, 0.72 * top),
                   arrowprops=dict(arrowstyle="-|>", color=vp.C_SIM, lw=0.9, mutation_scale=7))
    if len(div):
        b.text(div.U_m_s.mean() + 0.3, 0.68 * top, "diverges", ha="center", va="top", fontsize=7, color=vp.C_SIM)
    b.set_ylabel(r"static tip twist $\theta_s$ [deg]")
    for a_ in (a, b):
        a_.set_xlim(0, u_max_plot)
        a_.set_xlabel(r"$U_\infty$ [m/s]")
        if UD:   # in (b) the line stops below the "diverges" arrows
            a_.axvline(UD, color=vp.C_REF, ls=(0, (4, 2.5)), lw=0.8, ymax=1.0 if a_ is a else 0.6)
    lo, hi = a.get_ylim()
    a.set_ylim(0, hi * 1.08)
    if UD:
        a.text(UD + 0.4, 0.78 * a.get_ylim()[1], f"$U_D$ (p-k)\n{UD:.1f} m/s", ha="left", va="center", fontsize=7,
               color=vp.C_REF)
    if len(conv):
        r = conv.iloc[len(conv) // 2]
        vp.direct_label(a, float(r.U_m_s), float(r.twist_f_hz), "VarFlExI", vp.C_SIM, dx_pt=5, dy_pt=3, ha="left",
                        va="bottom")
    if roots is not None and pk:
        g = roots[(roots["mode"] == tors)].set_index("U_m_s").f_hz
        vp.direct_label(a, 2.5, float(g.loc[g.index[np.argmin(np.abs(g.index - 2.5))]]), "p-k torsion", vp.C_REF,
                        dx_pt=0, dy_pt=-16, ha="left", va="top")
        g = roots[(roots["mode"] == 0)].set_index("U_m_s").f_hz
        vp.direct_label(a, 4.0, float(g.loc[g.index[np.argmin(np.abs(g.index - 4.0))]]), "p-k 1st bending", vp.C_REF,
                        dx_pt=0, dy_pt=3, ha="left", va="bottom")
    # (c) twist histories at 16 and 20 m/s
    c = ax[0, 2]
    pick = {}
    for cs in cases:
        U = float(cs.cfg("fluid", "vinf"))
        if conv.empty or div.empty:
            break
        if abs(U - conv.U_m_s.max()) < 1e-6 or abs(U - div.U_m_s.min()) < 1e-6:
            pick[U] = fa.tip_series(cs)
    ymax = 0.0
    for U, ls in zip(sorted(pick), ("-", "--")):
        s = pick[U]
        c.plot(s["t_twist"], s["twist_deg"], color=vp.C_SIM, ls=ls, lw=1.0)
        ymax = max(ymax, float(np.nanmax(s["twist_deg"])))
        tt, th = np.asarray(s["t_twist"]), np.asarray(s["twist_deg"])
        if ls == "-":       # stable case: label under the curve at 80 % of the run
            i = int(0.8 * (len(tt) - 1))
            vp.direct_label(c, tt[i], th[i], f"{U:.0f} m/s", vp.C_SIM, dx_pt=0, dy_pt=-5, ha="center", va="top")
        else:               # divergent case: label left of its largest value
            i = int(np.nanargmax(th))
            vp.direct_label(c, tt[i], th[i], f"{U:.0f} m/s", vp.C_SIM, dx_pt=-5, dy_pt=-2, ha="right", va="top")
    if pick:
        c.set_xlim(0, max(float(s["t_twist"][-1]) for s in pick.values()))
        c.set_ylim(min(0.0, min(float(np.nanmin(s["twist_deg"])) for s in pick.values())) - 0.5, 1.08 * ymax)
    c.set_xlabel(r"$t$ [s]")
    c.set_ylabel(r"tip twist $\theta$ [deg]")
    for a_, l in zip(ax[0], "abc"):
        vp.panel_letter(a_, l)
    return save(fig, "fig8_divergence")


# --------------------------------------------------------------------------
# Appendix A: convergence (A1) and the N_span solutions (A2)
# --------------------------------------------------------------------------
A_QOI = (("CL_mean", "CL"), ("CD_mean", "CD"), ("s_mean", "s_tip"), ("f1_Hz", "f1"))
A_SETS = ("conv_dt", "conv_nspan", "conv_pps", "conv_solid_mesh")
A_TITLE = {"conv_dt": r"$\Delta t$", "conv_nspan": r"$N_\mathrm{span}$", "conv_pps": "particles per step",
           "conv_solid_mesh": "plate mesh"}
A_SLOPE = {"conv_dt": 2, "conv_nspan": 1}


def figA1_convergence(data: dict, save: Callable) -> Path | None:
    use = [s for s in A_SETS if s in data]
    if not use:
        return None
    fig, ax = _fig(1, len(use), 56, sharey=True)
    allv, curves = [], []
    for a, set_name in zip(ax[0], use):
        cases, meta, ct = data[set_name]
        lev = sorted([c for c in cases if c.complete and np.isfinite(c.h)], key=lambda c: c.h)
        h = np.array([c.h for c in lev])
        x = h / h.min()
        for qoi, q in A_QOI:
            fv = np.array([c.scalars.get(qoi, np.nan) for c in lev])
            row = ct[ct.qoi == qoi]
            if row.empty or not np.isfinite(row["f_ext"].iloc[0]):
                continue
            fe = float(row["f_ext"].iloc[0])
            e = np.abs(fv - fe) / abs(fe)
            xx, yy = _plot(a, x, e, **vp.style(Q[q]["color"], Q[q]["marker"]))
            allv.append(yy)
            curves.append((a, set_name, q, xx, yy))
        vp.refinement_axis(a, x, fractions=False)
        a.set_xlabel(r"$h/h_\mathrm{finest}$")
        vp.panel_letter(a, "abcd"[use.index(set_name)], A_TITLE.get(set_name))
    lo, hi = _decades(*allv, pad=0.2)
    vp.log_y(ax[0, 0], lo, hi * 10)
    ax[0, 0].set_ylabel(r"$|f_h-f_\mathrm{ext}|/|f_\mathrm{ext}|$")
    for a, set_name, q, xx, yy in curves:
        p = A_SLOPE.get(set_name)
        if p and q == "CD" and len(xx) >= 2:
            _tri(a, xx, yy, p, 0.3)
    _legend_top(fig, [_h(**vp.style(Q[q]["color"], Q[q]["marker"])) for _, q in A_QOI],
                [Q[q]["label"] for _, q in A_QOI])
    return save(fig, "figA1_convergence")


def figA2_nspan_solutions(cases, meta, save: Callable) -> Path | None:
    """N_span row only: tip deflection and C_L over the averaging window, mean spanwise C_l (half span)."""
    cases = [c for c in cases if c.complete and "stations" in c.series]
    if len(cases) < 2:
        return None
    cases = sorted(cases, key=lambda c: -c.h)            # coarse -> fine
    win = tuple(float(v) for v in meta["mean_window_tstar"])
    fig, ax = _fig(1, 3, 58)
    n = len(cases)
    shades = [plt.get_cmap("Blues")(0.35 + 0.65 * i / max(1, n - 1)) for i in range(n)]
    lss = [":", "-.", "--", "-"][-n:]
    for c, col, ls in zip(cases, shades, lss):
        kw = dict(color=col, ls=ls, lw=1.0)
        m = (c.series["tip_tstar"] >= win[0]) & (c.series["tip_tstar"] <= win[1])
        ax[0, 0].plot(c.series["tip_tstar"][m], 1e3 * c.series["tip_sstar"][m], **kw)
        m = (c.series["aero_tstar"] >= win[0]) & (c.series["aero_tstar"] <= win[1])
        ax[0, 1].plot(c.series["aero_tstar"][m], c.series["cl"][m], **kw)
        st = c.series["stations"]
        sub = st[(st["tstar"] >= win[0]) & (st["tstar"] <= win[1] + 1e-9)]
        prof = sub.groupby("station").agg(y=("y_cp_m", "mean"), v=("cl_section", "mean")).sort_values("y")
        yb = prof["y"].to_numpy() / c.series["scales"]["span"]
        tip = yb >= 0.7 - 1e-9
        ax[0, 2].plot(yb[tip], prof["v"].to_numpy()[tip], **kw)
    for a in ax[0, :2]:
        a.set_xlim(*win)
        a.set_xlabel(r"$tU_\infty/c_\mathrm{ref}$")
    ax[0, 0].set_ylabel(r"$10^3\,s_\mathrm{tip}/c_\mathrm{ref}$")
    ax[0, 1].set_ylabel(r"$C_L$")
    ax[0, 2].set_xlim(0.7, 1.0)
    for a in ax[0]:
        lo, hi = a.get_ylim()
        a.set_ylim(lo, hi + 0.12 * (hi - lo))
    ax[0, 2].set_xlabel(r"$y/b$")
    ax[0, 2].set_ylabel(r"$\overline{C}_l$")
    for a, l in zip(ax[0], "abc"):
        vp.panel_letter(a, l)
    _legend_top(fig, [_h(color=col, ls=ls, lw=1.0) for col, ls in zip(shades, lss)], [c.label for c in cases])
    return save(fig, "figA2_sweep_solutions")

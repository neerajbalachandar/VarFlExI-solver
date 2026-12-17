"""Paper Fig. 5 (MMS convergence, 2x2) from existing MMS result files only.

Panels, as in the manuscript:
  (a) plate: spatial (L2 of u0, w, theta_y; H1 of w) and temporal (u0, w, theta_y)
      refinement, plus the scalar generalized-alpha test;
  (b) interface transfer: force transfer (CRM, MC-CRM, MC-CRM_l, RBF; plate response e_w)
      and geometry transfer (CRM, RBF, P2 trace; leading-edge station error);
  (c) free-space rVPM: spatial and temporal (self-convergence) refinement;
  (d) coupled FSI (two-way), with the prescribed-structure and negative-control
      circulation errors.

Every legend entry carries the least-squares observed order over all levels (a
non-monotone sequence is marked "non-monotone" instead: no order is claimed).
x is the refinement parameter relative to the coarsest level, so spatial and
temporal sequences share an axis.

    python fig5_plot.py [--results studies/mms/results] [--output-dir studies/paper/figures]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parent.parent
PAPER_FIG = STUDY.parent / "paper" / "figures"
sys.path.insert(0, str(STUDY.parent / "common"))
import varflexi_post as vp  # noqa: E402

import matplotlib  # noqa: E402

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

C = vp.PALETTE
GREY = "0.45"


def read(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def ls_order(x, e) -> float:
    x, e = np.asarray(x, float), np.asarray(e, float)
    ok = np.isfinite(x) & np.isfinite(e) & (x > 0) & (e > 0)
    if ok.sum() < 2:
        return float("nan")
    return float(np.polyfit(np.log(x[ok]), np.log(e[ok]), 1)[0])


def _order_tag(x, e) -> str:
    x, e = np.asarray(x, float), np.asarray(e, float)
    o = np.argsort(-x)                       # coarse -> fine
    e = e[o]
    if np.any(np.diff(e) > 0):
        return "non-monotone"
    return f"{ls_order(x, e[np.argsort(o)]):.2f}"


def add(ax, x, y, label, color, marker="o", ls="-", *, hollow=False, order=True, lw=1.0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & (x > 0) & np.isfinite(y) & (y > 0)
    if ok.sum() == 0:
        return None
    x, y = x[ok], y[ok]
    xr = x / x.max()
    if order and ok.sum() >= 2:
        label = f"{label} ({_order_tag(x, y)})"
    ax.loglog(xr, y, ls=ls, marker=marker, color=color, lw=lw, ms=3.4,
              mfc="white" if hollow else color, mec=color, mew=0.8, label=label, zorder=3)
    return xr, y


def ref_slope(ax, order, x_fine, y_fine, x_coarse=1.0, factor=0.35, ls=(0, (4, 2)), label=True):
    """Reference line of slope ``order`` through (x_fine, factor*y_fine) up to x_coarse."""
    xs = np.array([x_fine, x_coarse])
    ys = factor * y_fine * (xs / x_fine) ** order
    ax.loglog(xs, ys, color=GREY, lw=0.8, ls=ls, label=f"slope {order:g}" if label else None, zorder=2)


def coupled_frame(results: Path, variant: str) -> pd.DataFrame | None:
    recs = []
    for d in sorted((results / "coupled" / variant).glob("level_*"), key=lambda p: int(p.name.split("_")[1])):
        f = d / "case_errors.json"
        if f.exists():
            e = json.loads(f.read_text())
            tmax = e.get("time_max", {})
            # *_max_t: max over time of the error norm / max over time of the reference norm
            recs.append({"r": e["level"]["r"], **e["final"],
                         "solid_e_w_max_t": tmax.get("solid_e_w"),
                         "solid_e_theta_y_max_t": tmax.get("solid_e_theta_y"),
                         "solid_e_u_max_t": tmax.get("solid_e_u")})
    return pd.DataFrame(recs) if recs else None


def _no_data(ax, what):
    ax.text(0.5, 0.5, f"{what}: not run", transform=ax.transAxes, ha="center", va="center", color="0.4")
    ax.set_xticks([])
    ax.set_yticks([])


def panel_plate(ax, res: Path) -> bool:
    sp = read(res / "structural" / "structural_spatial.csv")
    tm = read(res / "structural" / "structural_temporal_production_alpha.csv")
    sc = read(res / "structural" / "scalar_genalpha_production.csv")
    if sp is None and tm is None:
        _no_data(ax, "plate MMS")
        return False
    if sp is not None:
        add(ax, sp["h_span"], sp["e_w"], r"spatial $w$, $L^2$", C[2], "^")
        add(ax, sp["h_span"], sp["e_theta_y"], r"spatial $\theta_y$, $L^2$", C[1], "s")
        ru = add(ax, sp["h_span"], sp["e_u"], r"spatial $u_0$, $L^2$", C[0], "o")
        r = add(ax, sp["h_span"], sp["e_w_h1"], r"spatial $w$, $H^1$", C[3], "D")
        if r is not None:
            ref_slope(ax, 2, r[0][-1], r[1][-1], factor=0.3, ls=(0, (1, 1.5)))
        if ru is not None:
            ref_slope(ax, 3, ru[0][-1], ru[1][-1], factor=0.3)
    if tm is not None:
        add(ax, tm["dt"], tm["e_u"], r"temporal $u_0$", C[0], "o", "--", hollow=True)
        add(ax, tm["dt"], tm["e_w"], r"temporal $w$", C[2], "^", "--", hollow=True)
        add(ax, tm["dt"], tm["e_theta_y"], r"temporal $\theta_y$", C[1], "s", "--", hollow=True)
    if sc is not None:
        add(ax, sc["dt"], sc["rel_err"], r"scalar gen.-$\alpha$", C[4], "v", ":", hollow=True)
    ax.set_xlabel(r"$h/h_0$, $\Delta t/\Delta t_0$")
    return True


def panel_transfer(ax, res: Path) -> bool:
    tr = res / "transfer"
    forces = (("crm", "CRM", C[0], "o", "-"), ("mc_crm", "MC-CRM", C[1], "s", "-"),
              ("line_mccrm", r"MC-CRM$_\ell$", C[2], "^", "-"), ("rbf", "RBF", C[3], "D", "-"))
    disp = {m: read(tr / f"transfer_displacement_{m}.csv") for m in ("crm", "rbf", "trace")}
    drawn = False
    anchor = None
    for mode, lab, col, mk, ls in forces:
        d = read(tr / f"transfer_force_{mode}.csv")
        if d is not None:
            r = add(ax, d["h_panel"], d["e_response_w"], f"force {lab}", col, mk, ls)
            drawn = True
            if mode == "crm" and r is not None:
                anchor = r
    if anchor is not None:
        ref_slope(ax, 2, anchor[0][-1], anchor[1][-1], factor=0.3, ls=(0, (1, 1.5)))
    same = (disp["rbf"] is not None and disp["trace"] is not None and len(disp["rbf"]) == len(disp["trace"])
            and np.allclose(disp["rbf"]["e_le"], disp["trace"]["e_le"], rtol=1e-6))
    dlabels = (("crm", "displ. CRM (LE)", C[0], "o"),
               ("rbf", "displ. RBF = P2 trace (LE)" if same else "displ. RBF (LE)", C[3], "D"),
               ("trace", "displ. P2 trace (LE)", C[2], "^"))
    for mode, lab, col, mk in dlabels:
        d = disp[mode]
        if d is None or (mode == "trace" and same):
            continue
        r = add(ax, d["h_panel"], d["e_le"], lab, col, mk, "--", hollow=True)
        drawn = True
        if mode == "rbf" and r is not None:
            ref_slope(ax, 3, r[0][-1], r[1][-1], factor=0.3)
    if not drawn:
        _no_data(ax, "transfer MMS")
        return False
    ax.set_xlabel(r"$h_\mathrm{panel}/h_{\mathrm{panel},0}$")
    return True


def panel_vpm(ax, res: Path) -> bool:
    sp = read(res / "vpm" / "vpm_spatial.csv")
    tm = read(res / "vpm" / "vpm_temporal_selfconvergence.csv")
    if sp is None and tm is None:
        _no_data(ax, "rVPM MMS")
        return False
    if sp is not None:
        r = add(ax, sp["h"], sp["e_u"], r"spatial $u$", C[0], "o")
        add(ax, sp["h"], sp["e_omega"], r"spatial $\omega$", C[4], "s")
        if r is not None:
            # sigma ~ h^0.75: the O(sigma^2) smoothing error scales as h^1.5
            ref_slope(ax, 1.5, r[0][-1], r[1][-1], factor=0.4, ls=(0, (1, 1.5)))
    if tm is not None:
        r = add(ax, tm["dt"], tm["self_diff_u"], r"temporal $u$", C[0], "o", "--", hollow=True)
        add(ax, tm["dt"], tm["self_diff_omega"], r"temporal $\omega$", C[4], "s", "--", hollow=True)
        if r is not None:
            ref_slope(ax, 3, r[0][-1], r[1][-1], factor=0.3)
    ax.set_xlabel(r"$\ell_p/\ell_{p,0}$, $\Delta t/\Delta t_0$")
    return True


def panel_coupled(ax, res: Path) -> bool:
    two = coupled_frame(res, "two_way")
    pre = coupled_frame(res, "prescribed_structure")
    neg = coupled_frame(res, "bc_without_surface_velocity")
    if two is None or len(two) == 0:
        _no_data(ax, "coupled MMS")
        return False
    x = 1.0 / two["r"]
    r = add(ax, x, two["e_gamma"], r"$\Gamma$", C[0], "o")
    add(ax, x, two["e_force"], r"$F$", C[1], "s")
    add(ax, x, two["e_cp_geometry"], "CP geometry", C[3], "D")
    add(ax, x, two["solid_e_w"], r"plate $w$", C[2], "^")
    add(ax, x, two["solid_e_u"], r"plate $u_0$", C[4], "v")
    add(ax, x, two["e_vvpm_cp"], r"$u_\omega$ at CP", C[5], "P")
    add(ax, x, two["e_grid_u_ring"], r"grid $u_\omega$", C[6], "X")
    if pre is not None and len(pre):
        add(ax, 1.0 / pre["r"], pre["e_gamma"], r"$\Gamma$, prescribed structure", C[0], "o", "--", hollow=True)
    if neg is not None and len(neg):
        add(ax, 1.0 / neg["r"], neg["e_gamma"], r"$\Gamma$, negative control", "0.35", "o", ":", hollow=True)
    if r is not None:
        ref_slope(ax, 1, r[0][-1], r[1][-1], factor=4.0, ls=(0, (1, 1.5)))
        ref_slope(ax, 2, r[0][-1], r[1][-1], factor=0.3)
    ax.set_xlabel(r"$1/r$")
    return True


PANELS = (("(a) Plate", panel_plate), ("(b) Interface transfer", panel_transfer),
          ("(c) Free-space rVPM", panel_vpm), ("(d) Coupled FSI (two-way)", panel_coupled))


def plot_fig5(results: Path, output_dir: Path = PAPER_FIG, name: str = "fig5_mms") -> list[Path]:
    """Write ``output_dir/name.pdf`` (+ .png). Returns [] if no MMS result exists."""
    results, output_dir = Path(results), Path(output_dir)
    vp.set_style()
    fig, axes = plt.subplots(2, 2, figsize=(vp.DOUBLE_COLUMN, 1.02 * vp.DOUBLE_COLUMN))
    any_panel = False
    for ax, (title, draw) in zip(axes.flat, PANELS):
        ok = draw(ax, results)
        any_panel |= ok
        ax.set_title(title, loc="left", fontsize=8)
        if not ok:
            continue
        ax.set_ylabel("relative error")
        h, l = ax.get_legend_handles_labels()
        keep = [(hh, ll) for hh, ll in zip(h, l) if ll and not ll.startswith("_")]
        ax.legend(*zip(*keep), loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=6.2,
                  handlelength=2.6, columnspacing=1.0, labelspacing=0.25, frameon=False)
        ax.minorticks_on()
    if not any_panel:
        plt.close(fig)
        return []
    fig.tight_layout(h_pad=0.6, w_pad=1.2)
    path = vp.savefig(fig, output_dir / name)
    plt.close(fig)
    return [path]


def panel_plate_finite(ax, res: Path) -> bool:
    """Plate with rotation_model finite: spatial (static) and temporal (successive differences)."""
    sp = read(res / "structural" / "structural_spatial_finite.csv")
    tm = read(res / "structural" / "structural_temporal_finite_production_alpha_selfconvergence.csv")
    if sp is None and tm is None:
        _no_data(ax, "finite-rotation plate MMS")
        return False
    r = None
    if sp is not None:
        add(ax, sp["h_span"], sp["e_w"], r"spatial $w$, $L^2$", C[2], "^")
        add(ax, sp["h_span"], sp["e_theta_x"], r"spatial $\theta_x$, $L^2$", C[1], "s")
        add(ax, sp["h_span"], sp["e_u"], r"spatial $u_0$, $L^2$", C[0], "o")
        r = add(ax, sp["h_span"], sp["e_w_h1"], r"spatial $w$, $H^1$", C[3], "D")
        add(ax, sp["h_span"], sp["e_theta_h1"], r"spatial $\theta$, $H^1$", C[5], "P")
        if r is not None:
            ref_slope(ax, 2, r[0][-1], r[1][-1], factor=0.35)
            ref_slope(ax, 3, r[0][-1], r[1][-1], factor=0.02, ls=(0, (1, 1.5)))
    if tm is not None:
        rt = add(ax, tm["dt"], tm["d_u"], r"temporal $u_0$ ($\Delta t$ differences)", C[0], "o", "--", hollow=True)
        add(ax, tm["dt"], tm["d_w"], r"temporal $w$", C[2], "^", "--", hollow=True)
        add(ax, tm["dt"], tm["d_theta_x"], r"temporal $\theta_x$", C[1], "s", "--", hollow=True)
        if r is None and rt is not None:
            ref_slope(ax, 2, rt[0][-1], rt[1][-1], factor=0.35)
    ax.set_xlabel(r"$h/h_0$, $\Delta t/\Delta t_0$")
    return True


def panel_coupled_finite(ax, res: Path) -> bool:
    fin = coupled_frame(res, "two_way_finite")
    two = coupled_frame(res, "two_way")
    if fin is None or len(fin) == 0:
        _no_data(ax, "coupled MMS (finite rotations)")
        return False
    x = 1.0 / fin["r"]
    r = add(ax, x, fin["e_gamma"], r"$\Gamma$", C[0], "o")
    add(ax, x, fin["e_force"], r"$F$", C[1], "s")
    add(ax, x, fin["solid_e_w"], r"plate $w$", C[2], "^")
    add(ax, x, fin["solid_e_theta_x"], r"plate $\theta_x$", C[5], "P")
    add(ax, x, fin["solid_e_u"], r"plate $u_0$", C[4], "v")
    if two is not None and len(two):
        add(ax, 1.0 / two["r"], two["solid_e_w"], r"plate $w$, small-rotation two-way", C[2], "^", ":", hollow=True)
    if r is not None:
        ref_slope(ax, 1, r[0][-1], r[1][-1], factor=4.0, ls=(0, (1, 1.5)))
        ref_slope(ax, 2, r[0][-1], r[1][-1], factor=0.3)
    ax.set_xlabel(r"$1/r$")
    return True


def plot_fig5_finite(results: Path, output_dir: Path = PAPER_FIG, name: str = "fig5b_mms_finite") -> list[Path]:
    """Finite-rotation MMS (rotation_model finite): (a) plate, (b) coupled two-way. [] if not run."""
    results, output_dir = Path(results), Path(output_dir)
    vp.set_style()
    fig, axes = plt.subplots(1, 2, figsize=(vp.DOUBLE_COLUMN, 0.62 * vp.DOUBLE_COLUMN))
    any_panel = False
    for ax, (title, draw) in zip(axes.flat, (("(a) Plate, finite rotations", panel_plate_finite),
                                             ("(b) Coupled FSI, finite rotations", panel_coupled_finite))):
        ok = draw(ax, results)
        any_panel |= ok
        ax.set_title(title, loc="left", fontsize=8)
        if not ok:
            continue
        ax.set_ylabel("relative error")
        h, l = ax.get_legend_handles_labels()
        keep = [(hh, ll) for hh, ll in zip(h, l) if ll and not ll.startswith("_")]
        ax.legend(*zip(*keep), loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=6.2,
                  handlelength=2.6, columnspacing=1.0, labelspacing=0.25, frameon=False)
        ax.minorticks_on()
    if not any_panel:
        plt.close(fig)
        return []
    fig.tight_layout(w_pad=1.2)
    path = vp.savefig(fig, output_dir / name)
    plt.close(fig)
    return [path]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=None, help="MMS results (default: from mms_config.yaml)")
    ap.add_argument("--output-dir", type=Path, default=PAPER_FIG, help="default: studies/paper/figures")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load((STUDY / "mms_config.yaml").read_text())
    res = a.results or (ROOT / cfg["output_dir"])
    for p in plot_fig5(res, a.output_dir) + plot_fig5_finite(res, a.output_dir):
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

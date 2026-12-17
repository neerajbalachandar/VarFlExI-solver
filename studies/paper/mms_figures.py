"""Seven single-axes MMS figures for the section "Code verification by the method of manufactured
solutions" (production configuration: MC-CRM_l loads, CRM geometry, small-rotation plate).

The manuscript arranges them with ``subfigure``:

* ``fig:mms_components`` (2 x 2): mms_plate_space, mms_plate_time, mms_transfer, mms_particles
* ``fig:mms_coupled``    (1 x 3): mms_coupled_interface, mms_coupled_plate, mms_negative_control

Every value comes from a result file of ``studies/mms/results``; a missing file skips its figure.
Output: ``<out>/<name>.pdf`` (vector) and ``<out>/.cache/<name>.png`` (300 dpi, for checking by eye).
Also writes ``studies/mms/tables/coupled_line_mccrm_two_way_errors.csv`` (errors per level,
successive and least-squares orders of the production two-way coupled run).

    python mms_figures.py [--results studies/mms/results] [--out studies/paper/figures/mms]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
sys.path.insert(0, str(STUDIES / "common"))
sys.path.insert(0, str(STUDIES / "mms" / "analysis"))
import varflexi_post as vp  # noqa: E402
from fig5_plot import coupled_frame, ls_order  # noqa: E402

import matplotlib  # noqa: E402

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mt  # noqa: E402

MM = 1.0 / 25.4
FIGSIZE = (80 * MM, 62 * MM)
LW, MS = 1.0, 4.0

# One colour and marker per quantity, used in all seven figures.
STYLE: dict[str, tuple[str, str]] = {
    "w": ("#0072B2", "o"),
    "theta_x": ("#E69F00", "s"),
    "theta_y": ("#D55E00", "D"),
    "u0": ("#009E73", "^"),
    "gamma": ("#0072B2", "o"),
    "force": ("#D55E00", "s"),
    "edge": ("#009E73", "^"),
    "cp": ("#56B4E9", "v"),
    "velocity": ("#0072B2", "o"),
    "vorticity": ("#CC79A7", "s"),
    "negative": ("#000000", "x"),
    # transfer figure: the load curve is a deflection (w style); the two geometry curves are edge
    # positions (leading edge = edge style, trailing edge its own colour so the pair stays separable)
    "leading_edge": ("#009E73", "^"),
    "trailing_edge": ("#CC79A7", "v"),
}

X_LABEL = {
    "h": r"element size $h$ [m]",
    "dt": r"time step $\Delta t$ [s]",
    "panel": r"panel width $b/N_\mathrm{span}$ [m]",
    "lp": r"particle spacing $\ell_p$ [m]",
    "r": r"refinement level $1/r$",
}
Y_LABEL = "relative error"


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _style() -> None:
    vp.set_style()
    plt.rcParams.update({"axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "lines.linewidth": LW, "lines.markersize": MS,
                         "xtick.major.size": 3.0, "ytick.major.size": 3.0, "ytick.minor.size": 1.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "ytick.minor.width": 0.5})


def _clean(x, y) -> tuple[np.ndarray, np.ndarray]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    o = np.argsort(x[m])
    return x[m][o], y[m][o]


def _curve(ax, x, y, key: str, label: str, ls="-"):
    x, y = _clean(x, y)
    c, mk = STYLE[key]
    ms = MS * (0.9 if mk == "D" else 1.15 if mk == "x" else 1.0)
    ax.plot(x, y, ls=ls, color=c, lw=LW, marker=mk, ms=ms, mfc=c, mec=c,
            mew=1.0 if mk == "x" else 0.6, label=label, zorder=3, clip_on=False)
    return x, y


def _slope(ax, x, y, p: float):
    """Dashed black line of slope p through the finest point of (x, y), shifted down by 2."""
    x, y = _clean(x, y)
    xs = np.array([x[0], x[-1]])
    ys = 0.5 * y[0] * (xs / x[0]) ** p
    ax.plot(xs, ys, color="k", lw=0.6, ls=(0, (2.5, 2)), label=f"slope {p:g}", zorder=2)
    return ys


def _lowest(curves: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """The curve with the smallest error at its finest point."""
    return min(curves, key=lambda c: c[1][0])


def _tick(v: float, fractions: bool) -> str:
    if fractions:
        n = 1.0 / v
        return "1" if abs(n - 1) < 1e-9 else f"1/{round(n):d}"
    return f"{v:g}"


def _axes(ax, levels, xlabel: str, fractions: bool = False) -> None:
    lv = sorted({float(v) for v in levels})
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(mt.FixedLocator(lv))
    ax.xaxis.set_major_formatter(mt.FixedFormatter([_tick(v, fractions) for v in lv]))
    ax.xaxis.set_minor_locator(mt.NullLocator())
    pad = (lv[-1] / lv[0]) ** 0.06
    ax.set_xlim(lv[0] / pad, lv[-1] * pad)
    ax.yaxis.set_major_locator(mt.LogLocator(base=10, subs=(1.0,), numticks=20))
    ax.yaxis.set_major_formatter(mt.LogFormatterMathtext(base=10))
    ax.yaxis.set_minor_locator(mt.LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=20))
    ax.yaxis.set_minor_formatter(mt.NullFormatter())
    ax.set_xlabel(xlabel)
    ax.set_ylabel(Y_LABEL)


def _ylim(ax) -> None:
    ys = np.concatenate([np.asarray(l.get_ydata(), float) for l in ax.get_lines()])
    ys = ys[np.isfinite(ys) & (ys > 0)]
    lo, hi = ys.min() / 1.7, ys.max() * 1.7                   # data range plus a small margin
    if np.floor(np.log10(hi)) - np.ceil(np.log10(lo)) < 1:    # keep at least two labelled decades
        lo, hi = min(lo, 10 ** np.floor(np.log10(lo))), max(hi, 10 ** np.ceil(np.log10(hi)))
    ax.set_ylim(lo, hi)


def _overlaps(fig, ax, leg) -> bool:
    """True if the legend box touches any plotted line or marker (display coordinates)."""
    fig.canvas.draw()
    bb = leg.get_window_extent().padded(2.0)
    rad = MS * fig.dpi / 72.0 * 0.6
    for ln in ax.get_lines():
        xy = ax.transData.transform(np.column_stack([ln.get_xdata(), ln.get_ydata()]))
        pts = [xy]
        for a, b in zip(xy[:-1], xy[1:]):             # straight in display space on log axes
            pts.append(a + np.linspace(0, 1, 40)[:, None] * (b - a))
        pts = np.vstack(pts)
        inside = ((pts[:, 0] > bb.x0 - rad) & (pts[:, 0] < bb.x1 + rad) &
                  (pts[:, 1] > bb.y0 - rad) & (pts[:, 1] < bb.y1 + rad))
        if inside.any():
            return True
    return False


LOCS = ("upper left", "lower right", "upper right", "lower left", "center left", "center right")


def _legend(fig, ax) -> str:
    """Place a one-column, frameless legend where it covers no data; widen the y-range if needed."""
    _ylim(ax)
    for _ in range(6):
        for loc in LOCS:
            leg = ax.legend(loc=loc, ncol=1, frameon=False, handlelength=2.3, handletextpad=0.5,
                            labelspacing=0.3, borderaxespad=0.4)
            if not _overlaps(fig, ax, leg):
                return loc
            leg.remove()
        lo, hi = ax.get_ylim()                        # make room: half a decade at the top
        ax.set_ylim(lo, hi * 10 ** 0.5)
    ax.legend(loc="upper left", ncol=1, frameon=False)
    return "upper left (forced)"


def _new():
    _style()
    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    return fig, ax


def _save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    (out / ".cache").mkdir(exist_ok=True)
    pdf = out / f"{name}.pdf"
    fig.savefig(pdf)
    fig.savefig(out / ".cache" / f"{name}.png", dpi=300)
    plt.close(fig)
    return pdf


def _read_csv(p: Path, missing: list[str]) -> pd.DataFrame | None:
    if not p.exists():
        missing.append(str(p))
        return None
    return pd.read_csv(p)


def _levels_json(base: Path, variant: str, missing: list[str]) -> pd.DataFrame | None:
    d = base / "coupled" / variant
    files = sorted(d.glob("level_*/case_errors.json"))
    if not files:
        missing.append(str(d / "level_*/case_errors.json"))
        return None
    return coupled_frame(base, variant)


# --------------------------------------------------------------------------
# the seven figures; each returns (pdf or None, missing files, legend location)
# --------------------------------------------------------------------------
def mms_plate_space(res: Path, out: Path):
    miss: list[str] = []
    d = _read_csv(res / "structural" / "structural_spatial.csv", miss)
    if d is None:
        return None, miss, ""
    fig, ax = _new()
    cs = [_curve(ax, d.h_span, d[c], k, lab) for c, k, lab in (
        ("e_w", "w", r"deflection $w$"), ("e_theta_x", "theta_x", r"rotation $\theta_x$"),
        ("e_theta_y", "theta_y", r"rotation $\theta_y$"), ("e_u", "u0", r"in-plane displacement $u_0$"))]
    _slope(ax, *_lowest(cs), 3)
    _axes(ax, d.h_span, X_LABEL["h"])
    loc = _legend(fig, ax)
    return _save(fig, out, "mms_plate_space"), miss, loc


def mms_plate_time(res: Path, out: Path):
    miss: list[str] = []
    d = _read_csv(res / "structural" / "structural_temporal_production_alpha.csv", miss)
    if d is None:
        return None, miss, ""
    fig, ax = _new()
    cs = [_curve(ax, d.dt, d[c], k, lab) for c, k, lab in (
        ("e_w", "w", r"deflection $w$"), ("e_theta_y", "theta_y", r"rotation $\theta_y$"),
        ("e_u", "u0", r"in-plane displacement $u_0$"))]
    _slope(ax, *_lowest(cs), 2)
    _axes(ax, d.dt, X_LABEL["dt"])
    loc = _legend(fig, ax)
    return _save(fig, out, "mms_plate_time"), miss, loc


def mms_transfer(res: Path, out: Path):
    miss: list[str] = []
    f = _read_csv(res / "transfer" / "transfer_force_line_mccrm.csv", miss)
    g = _read_csv(res / "transfer" / "transfer_displacement_crm.csv", miss)
    if f is None or g is None:
        return None, miss, ""
    fig, ax = _new()
    cs = [_curve(ax, f.h_panel, f.e_response_w, "w", "load transfer, deflection"),
          _curve(ax, g.h_panel, g.e_le, "leading_edge", "geometry transfer, leading edge"),
          _curve(ax, g.h_panel, g.e_te, "trailing_edge", "geometry transfer, trailing edge")]
    _slope(ax, *_lowest(cs), 2)
    _axes(ax, np.union1d(f.h_panel, g.h_panel), X_LABEL["panel"])
    loc = _legend(fig, ax)
    return _save(fig, out, "mms_transfer"), miss, loc


def mms_particles(res: Path, out: Path):
    miss: list[str] = []
    d = _read_csv(res / "vpm" / "vpm_spatial.csv", miss)
    if d is None:
        return None, miss, ""
    fig, ax = _new()
    cs = [_curve(ax, d.h, d.e_u, "velocity", r"velocity $\boldsymbol{u}$"),
          _curve(ax, d.h, d.e_omega, "vorticity", r"vorticity $\boldsymbol{\omega}$")]
    _slope(ax, *_lowest(cs), 1.5)
    _axes(ax, d.h, X_LABEL["lp"])
    loc = _legend(fig, ax)
    return _save(fig, out, "mms_particles"), miss, loc


def mms_coupled_interface(res: Path, out: Path):
    miss: list[str] = []
    t = _levels_json(res / "line_mccrm", "two_way", miss)
    if t is None:
        return None, miss, ""
    x = 1.0 / t.r
    fig, ax = _new()
    cs = [_curve(ax, x, t[c], k, lab) for c, k, lab in (
        ("e_gamma", "gamma", r"circulation $\Gamma$"), ("e_force", "force", r"force $\boldsymbol{F}$"),
        ("e_edge_geometry", "edge", "edge positions"), ("e_cp_geometry", "cp", "control-point positions"))]
    _slope(ax, *_lowest(cs), 1)
    _axes(ax, x, X_LABEL["r"], fractions=True)
    loc = _legend(fig, ax)
    return _save(fig, out, "mms_coupled_interface"), miss, loc


def mms_coupled_plate(res: Path, out: Path):
    miss: list[str] = []
    t = _levels_json(res / "line_mccrm", "two_way", miss)
    if t is None:
        return None, miss, ""
    x = 1.0 / t.r
    fig, ax = _new()
    cs = [_curve(ax, x, t[c], k, lab) for c, k, lab in (
        ("solid_e_w_max_t", "w", r"deflection $w$"), ("solid_e_theta_y_max_t", "theta_y", r"rotation $\theta_y$"),
        ("solid_e_u_max_t", "u0", r"in-plane displacement $u_0$"))]
    _slope(ax, *_lowest(cs), 1)
    _axes(ax, x, X_LABEL["r"], fractions=True)
    loc = _legend(fig, ax)
    return _save(fig, out, "mms_coupled_plate"), miss, loc


def mms_negative_control(res: Path, out: Path):
    miss: list[str] = []
    t = _levels_json(res, "two_way", miss)                       # CRM runs: the control exists only with CRM
    n = _levels_json(res, "bc_without_surface_velocity", miss)
    if t is None or n is None:
        return None, miss, ""
    fig, ax = _new()
    two = _curve(ax, 1.0 / t.r, t.e_gamma, "gamma", "circulation, two-way coupling")
    _curve(ax, 1.0 / n.r, n.e_gamma, "negative", "circulation, surface velocity\nomitted from the source",
           ls=(0, (6, 2.5)))
    _slope(ax, *two, 1)                                           # under the two-way curve only
    _axes(ax, np.union1d(1.0 / t.r, 1.0 / n.r), X_LABEL["r"], fractions=True)
    loc = _legend(fig, ax)
    return _save(fig, out, "mms_negative_control"), miss, loc


FIGURES: dict[str, Callable] = {
    "mms_plate_space": mms_plate_space,
    "mms_plate_time": mms_plate_time,
    "mms_transfer": mms_transfer,
    "mms_particles": mms_particles,
    "mms_coupled_interface": mms_coupled_interface,
    "mms_coupled_plate": mms_coupled_plate,
    "mms_negative_control": mms_negative_control,
}


def make_all(res: Path, out: Path, verbose: bool = True) -> dict[str, tuple[Path | None, str]]:
    """Draw every figure. Returns {name: (pdf or None, note)}; the note names missing files."""
    res, out = Path(res), Path(out)
    done: dict[str, tuple[Path | None, str]] = {}
    for name, fn in FIGURES.items():
        pdf, miss, loc = fn(res, out)
        if pdf is None:
            note = "missing: " + ", ".join(miss)
            if verbose:
                print(f"[skip] {name}: {note}")
        else:
            note = f"legend {loc}"
            if verbose:
                print(f"[ok]   {name}: {pdf} ({note})")
        done[name] = (pdf, note)
    return done


# --------------------------------------------------------------------------
# errors and orders of the production two-way coupled run
# --------------------------------------------------------------------------
PARTICLE_KEYS = ("e_vvpm_cp", "e_grid_u_ring", "e_grid_omega")


def coupled_error_table(res: Path, out_csv: Path) -> pd.DataFrame | None:
    """Errors per level, orders between successive levels and the least-squares order (x = 1/r),
    for every quantity of results/line_mccrm/coupled/two_way, norms ``final`` (t_c) and ``time_max``."""
    d = Path(res) / "line_mccrm" / "coupled" / "two_way"
    files = sorted(d.glob("level_*/case_errors.json"), key=lambda p: int(p.parent.name.split("_")[1]))
    if not files:
        return None
    lv = [json.loads(f.read_text()) for f in files]
    r = np.array([e["level"]["r"] for e in lv], float)
    x = 1.0 / r
    rows = []
    for norm in ("final", "time_max"):
        keys = list(dict.fromkeys(k for e in lv for k in e.get(norm, {})))
        for k in PARTICLE_KEYS:                       # asked for in both norms; time_max does not store them
            if k not in keys:
                keys.append(k)
        for k in keys:
            e = np.array([float(L.get(norm, {}).get(k, np.nan)) for L in lv])
            rec = {"norm": norm, "quantity": k}
            rec.update({f"e_r{int(ri)}": v for ri, v in zip(r, e)})
            for i in range(len(r) - 1):
                p = np.log(e[i] / e[i + 1]) / np.log(x[i] / x[i + 1]) if e[i] > 0 and e[i + 1] > 0 else np.nan
                rec[f"p_r{int(r[i])}_r{int(r[i + 1])}"] = p
            rec["p_ls"] = ls_order(x, e)
            rec["note"] = "" if np.isfinite(e).all() else "not written to case_errors.json for this norm"
            rows.append(rec)
    t = pd.DataFrame(rows)
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out_csv, index=False, float_format="%.6g")
    return t


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=STUDIES / "mms" / "results")
    ap.add_argument("--out", type=Path, default=HERE / "figures" / "mms")
    ap.add_argument("--table", type=Path, default=STUDIES / "mms" / "tables" / "coupled_line_mccrm_two_way_errors.csv")
    a = ap.parse_args(argv)
    make_all(a.results, a.out)
    t = coupled_error_table(a.results, a.table)
    if t is None:
        print("[skip] coupled error table: results/line_mccrm/coupled/two_way/level_*/case_errors.json missing")
    else:
        print(f"wrote {a.table}")
        with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 200,
                               "display.float_format", "{:.3g}".format):
            print(t.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

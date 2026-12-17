"""Six single-axes figures for the section "Validation: heaving experiments" (Heathcote et al. 2008).

The manuscript arranges them with ``subfigure``:

* ``fig:val_history`` (1 x 2): val_history_flexible, val_history_inflexible
* ``fig:val_sweep``   (2 x 2): val_amplitude_flexible, val_amplitude_inflexible,
                                val_lag_flexible, val_lag_inflexible

The loaders, the case selection (``primary``), the harmonic fit and the two-period trace from a
root top-dead-centre come from ``heathcote_analysis.py``; nothing is re-implemented here. The
style (size, fonts, legend placement) is that of ``mms_figures.py``.
Output: ``<out>/<name>.pdf`` and ``<out>/.cache/<name>.png`` (300 dpi, for checking by eye).

    python validation_figures.py [--out studies/paper/figures/validation]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
HC = STUDIES / "heathcote_validation"
for _p in (STUDIES / "common", HC / "analysis", HERE):
    sys.path.insert(0, str(_p))
import heathcote_analysis as ha  # noqa: E402
import mms_figures as MF  # noqa: E402  (shared single-axes style: size, fonts, legend test, saving)

import matplotlib  # noqa: E402

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mt  # noqa: E402

SETS = ["fig3_kg182", "fig4_kg_sweep"]          # paper cases only (no smoke, legacy_properties, resolution)
PLATES = ("flexible", "inflexible")
KG_HISTORY = 1.82
HISTORY_YLIM = (-2.2, 2.2)

# One style per series, used in all six figures.
STYLE: dict[str, dict] = {
    "root": dict(color="k", ls=(0, (4, 2.5)), lw=0.8, marker=None),
    "sim_history": dict(color="#0072B2", ls="-", lw=MF.LW, marker=None),
    "sim_sweep": dict(color="#0072B2", ls="-", lw=MF.LW, marker="s", ms=MF.MS, mfc="#0072B2", mec="#0072B2",
                      mew=0.6),
    "exp": dict(color="k", ls="none", marker="o", ms=MF.MS, mfc="none", mec="k", mew=0.7),
}
LABEL = {"root": "root, prescribed", "tip_sim": "tip, VarFlExI", "tip_exp": "tip, Heathcote et al. (2008)",
         "sim": "VarFlExI", "exp": "Heathcote et al. (2008)"}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _new():
    MF._style()
    return plt.subplots(figsize=MF.FIGSIZE, layout="constrained")


def _legend(fig, ax, grow: bool = True) -> tuple[str, bool]:
    """One-column frameless legend where it covers no data. With ``grow`` the y-range is widened
    at the top until a free place exists. Returns (location, overlap-free)."""
    kw = dict(ncol=1, frameon=False, handlelength=2.3, handletextpad=0.5, labelspacing=0.3, borderaxespad=0.4)
    for _ in range(12 if grow else 1):
        for loc in MF.LOCS + ("upper center", "lower center"):
            leg = ax.legend(loc=loc, **kw)
            if not MF._overlaps(fig, ax, leg):
                return loc, True
            leg.remove()
        if not grow:
            break
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.08 * (hi - lo))
    ax.legend(loc="upper left", **kw)
    return "upper left", False


def _ticks(ax) -> None:
    ax.xaxis.set_minor_locator(mt.NullLocator())
    ax.yaxis.set_minor_locator(mt.NullLocator())
    ax.grid(False)


def _missing(results, plate: str, kg: float | None = None) -> bool:
    return not ha.primary(results, plate, kg)


# --------------------------------------------------------------------------
# figures; each returns (pdf or None, note)
# --------------------------------------------------------------------------
def history(results, exp, plate: str, out: Path, ylim=HISTORY_YLIM, grow: bool = False):
    name = f"val_history_{plate}"
    rs = ha.primary(results, plate, KG_HISTORY)
    if not rs or rs[0].trace is None:
        return None, f"no fitted {plate} case at kG = {KG_HISTORY} in {SETS}"
    r = rs[0]
    e = exp.get(plate, {})
    if "fig4" not in e:
        return None, f"experiment data/Fig4_{ha.EXP_FILES[plate]}.csv missing"
    fig, ax = _new()
    tau = np.linspace(0.0, 2.0, 801)
    ax.plot(tau, np.cos(2.0 * np.pi * tau), label=LABEL["root"], zorder=2, **STYLE["root"])
    ax.plot(r.trace["tau"], r.trace["tip"], label=LABEL["tip_sim"], zorder=3, **STYLE["sim_history"])
    ax.plot(e["fig4"][:, 0], e["fig4"][:, 1], label=LABEL["tip_exp"], zorder=4, clip_on=False, **STYLE["exp"])
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(*ylim)
    ax.xaxis.set_major_locator(mt.FixedLocator([0, 0.5, 1, 1.5, 2]))
    ax.xaxis.set_major_formatter(mt.FixedFormatter(["0", "0.5", "1", "1.5", "2"]))
    ax.yaxis.set_major_locator(mt.MultipleLocator(1.0))
    _ticks(ax)
    ax.set_xlabel(r"$t/T$")
    ax.set_ylabel(r"$s/a_{\mathrm{root}}$")
    loc, ok = _legend(fig, ax, grow=grow)
    return fig, (r, loc, ok)


def sweep(results, exp, plate: str, qty: str, out: Path):
    kind = {"R": "amplitude", "lag_deg": "lag"}[qty]
    key = {"R": "fig5a", "lag_deg": "fig5b"}[qty]
    name = f"val_{kind}_{plate}"
    rs = ha.primary(results, plate)
    e = exp.get(plate, {})
    if len(rs) < 2:
        return None, f"fewer than two fitted {plate} cases in {SETS}"
    if key not in e:
        return None, f"experiment data/Fig5({'a' if key == 'fig5a' else 'b'})_{ha.EXP_FILES[plate]}.csv missing"
    fig, ax = _new()
    kg = np.array([r["kG"] for r in rs])
    y = np.array([r[qty] for r in rs])
    o = np.argsort(kg)
    ax.plot(kg[o], y[o], label=LABEL["sim"], zorder=3, clip_on=False, **STYLE["sim_sweep"])
    ax.plot(e[key][:, 0], e[key][:, 1], label=LABEL["exp"], zorder=4, clip_on=False, **STYLE["exp"])
    ax.set_xlim(0.2, 2.0)
    ax.xaxis.set_major_locator(mt.FixedLocator([0.4, 0.8, 1.2, 1.6, 2.0]))
    ax.xaxis.set_major_formatter(mt.FixedFormatter(["0.4", "0.8", "1.2", "1.6", "2.0"]))
    _ticks(ax)
    ys = np.concatenate([y, e[key][:, 1]])
    pad = 0.06 * (ys.max() - ys.min())
    ax.set_ylim(ys.min() - pad, ys.max() + pad)
    ax.set_xlabel(r"$k_G$")
    ax.set_ylabel(r"$a_{\mathrm{tip}}/a_{\mathrm{root}}$" if qty == "R" else "tip phase lag [deg]")
    loc, ok = _legend(fig, ax)
    return fig, (rs, loc, ok)


def make_all(out: Path, results=None, exp=None, verbose: bool = True) -> dict[str, tuple[Path | None, str]]:
    out = Path(out)
    if results is None:
        results = ha.collect(HC / "results", SETS)
    results = [r for r in results if r.set_name in SETS]
    exp = exp if exp is not None else ha.load_experiment()
    done: dict[str, tuple[Path | None, str]] = {}

    def keep(name, fig, info):
        if fig is None:
            done[name] = (None, info)
        else:
            loc, ok = info[1], info[2]
            done[name] = (MF._save(fig, out, name), f"legend {loc}" + ("" if ok else " (OVERLAPS DATA)"))
        if verbose:
            p, note = done[name]
            print(f"[{'ok' if p else 'skip'}]{'   ' if p else ' '}{name}: {p or ''} {note}")

    # Both history plots share one y-range so the plates compare at a glance. It starts at
    # HISTORY_YLIM; if a legend cannot be placed without covering data, the top is raised just enough
    # (in the plot that needs most) and the same range is used for both.
    top = HISTORY_YLIM[1]
    for plate in PLATES:
        fig, info = history(results, exp, plate, out, grow=True)
        if fig is not None:
            top = max(top, fig.axes[0].get_ylim()[1])
            plt.close(fig)
    ylim = (HISTORY_YLIM[0], top)
    if verbose and top > HISTORY_YLIM[1] + 1e-12:
        print(f"[note] history y-range raised to ({ylim[0]:g}, {top:.2f}) so the legend covers no data")
    for plate in PLATES:
        fig, info = history(results, exp, plate, out, ylim=ylim)
        keep(f"val_history_{plate}", fig, info)
    for qty, kind in (("R", "amplitude"), ("lag_deg", "lag")):
        for plate in PLATES:
            fig, info = sweep(results, exp, plate, qty, out)
            keep(f"val_{kind}_{plate}", fig, info)
    return done


def validation_table(results=None, exp=None, tab: Path | None = None) -> pd.DataFrame:
    """Regenerate heathcote_validation_table.{csv,tex} with the study's own function."""
    if results is None:
        results = ha.collect(HC / "results", SETS)
    results = [r for r in results if r.set_name in SETS]
    exp = exp if exp is not None else ha.load_experiment()
    old = ha.TAB
    ha.TAB = Path(tab) if tab is not None else HC / "tables"
    try:
        return ha.validation_table(results, exp)
    finally:
        ha.TAB = old


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "figures" / "validation")
    a = ap.parse_args(argv)
    results = ha.collect(HC / "results", SETS)
    exp = ha.load_experiment()
    make_all(a.out, results, exp)
    df = validation_table(results, exp)
    t = df[np.isfinite(df.R_exp)][["plate", "kG", "R_sim", "R_exp", "R_err_pct", "lag_sim_deg", "lag_exp_deg",
                                    "lag_err_deg", "exp_source"]].copy()
    print(t.round({"kG": 2, "R_sim": 3, "R_exp": 3, "R_err_pct": 1, "lag_sim_deg": 1, "lag_exp_deg": 1,
                   "lag_err_deg": 1}).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

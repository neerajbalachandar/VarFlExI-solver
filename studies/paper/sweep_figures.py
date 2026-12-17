"""Eleven single-axes figures and two tables for Appendix A.1 (convergence of the coupled solution).

Data: the completed ``conv_dt``, ``conv_nspan``, ``conv_pps`` and ``conv_solid_mesh`` sets of
``studies/parameter_sweeps`` (one quantity refined per set, the others at Table 3: dt 1 ms,
N_span 80, 1 particle per step, 50 x 150 plate; the Table 3 case ``conv_dt/dt_0.001`` is shared).
Loading, time means, the damped-oscillator fit and the Richardson/GCI arithmetic are those of
``parameter_sweeps/analysis/sensitivity_analysis.py`` (``load_set_cases``, ``build_series``,
``compute_scalars``, ``convergence_table``); nothing is re-implemented here.

The manuscript arranges the figures with ``subfigure``:

* ``fig:sweep_baseline``   (1 x 2): sweep_baseline_tip, sweep_baseline_cl
* ``fig:sweep_nspan``      (1 x 3): sweep_nspan_tip, sweep_nspan_cl, sweep_nspan_sectional_cl
* ``fig:sweep_transients`` (1 x 2): sweep_dt_tip, sweep_pps_tip
* ``fig:sweep_errors``     (2 x 2): sweep_error_dt, sweep_error_nspan, sweep_error_pps, sweep_error_mesh

Tables (``studies/paper/tables``): ``tabA1_convergence.tex`` (observed order or "formal", GCI_fine per
refined quantity) and ``tabA1b_baseline_error.tex`` (Table 3 level against the extrapolate).
Output: ``<out>/<name>.pdf`` (vector) and ``<out>/.cache/<name>.png`` (300 dpi, for checking by eye).

    python sweep_figures.py [--out studies/paper/figures/sweeps] [--tables studies/paper/tables]
"""

from __future__ import annotations

import argparse
import math
import sys
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
PS = STUDIES / "parameter_sweeps"
for _p in (STUDIES / "common", PS / "analysis", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import sensitivity_analysis as sa  # noqa: E402
import mms_figures as MF  # noqa: E402  (shared single-axes style: fonts, legend test, saving)

import matplotlib  # noqa: E402

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

MM = MF.MM
FIGSIZE = MF.FIGSIZE                       # 80 x 62 mm
FIGSIZE_NSPAN = (54 * MM, 50 * MM)         # three across the text width
LW, MS = MF.LW, MF.MS

SETS = ("conv_dt", "conv_nspan", "conv_pps", "conv_solid_mesh")
BASELINE = ("conv_dt", "dt_0.001")         # Table 3 discretisation, shared by every set

# One colour and marker per quantity, shared by the four error plots. The overbar is the time mean over the
# averaging window (no "mean" in the labels: with it the legend fits in no corner of the pps plot).
QUANT: dict[str, tuple[str, str, str]] = {
    "CL_mean": ("#0072B2", "o", r"lift coefficient $\overline{C}_L$"),
    "CD_mean": ("#D55E00", "s", r"drag coefficient $\overline{C}_D$"),
    "s_mean": ("#009E73", "^", r"tip deflection $\overline{s}_\mathrm{tip}$"),
    "f1_Hz": ("#CC79A7", "D", r"first frequency $f_1$"),
}
ERR_YLIM = (1e-8, 1e0)   # common to the four error plots; from 1e-7 the legend fits in no corner of nspan/pps
X_LABEL = {
    "conv_dt": r"time step $\Delta t$ [ms]",
    "conv_nspan": r"panel width $b/N_\mathrm{span}$ [mm]",
    "conv_pps": r"release spacing $U_\infty\Delta t/p$ [mm]",
    "conv_solid_mesh": r"plate element size $\sqrt{bc/(n_xn_y)}$ [mm]",
}
ROW_TITLE = {"conv_dt": r"$\Delta t$", "conv_nspan": r"$N_\mathrm{span}$",
             "conv_pps": "particles per step", "conv_solid_mesh": "plate mesh"}
T_LABEL = r"$tU_\infty/c_\mathrm{ref}$"
S_LABEL = r"$10^3\,s_\mathrm{tip}/c_\mathrm{ref}$"


# --------------------------------------------------------------------------
# data (existing analysis functions only)
# --------------------------------------------------------------------------
def load(spec: dict | None = None, results: Path = PS / "results") -> dict[str, tuple[list, dict, pd.DataFrame]]:
    """{set: (cases, meta, convergence table)}, as paper_results.tableA1_gci builds it."""
    spec = spec or sa.load_spec(PS / "cases.yaml")
    out = {}
    for s in SETS:
        if s not in spec["sets"]:
            continue
        meta = sa.set_meta(spec, s)
        cases = sa.load_set_cases(spec, s, results)
        for c in cases:
            if c.case is not None:
                sa.build_series(c)
                sa.compute_scalars(c, meta)
        out[s] = (cases, meta, sa.convergence_table(cases, meta))
    return out


def level(set_name: str, c) -> tuple[float, str]:
    """Refinement measure (ms or mm) and legend label of a case, from its run manifest."""
    d = c.case.manifest["derived"]
    sc = c.series["scales"]
    if set_name == "conv_dt":
        dt = 1e3 * float(d["dt_s"])
        return dt, rf"$\Delta t={dt:g}$ ms"
    if set_name == "conv_nspan":
        n = int(d["n_span"])
        return 1e3 * sc["span"] / n, rf"$N_\mathrm{{span}}={n}$"
    if set_name == "conv_pps":
        p = int(c.case.cfg("fluid", "particles_per_step"))
        return 1e3 * float(d["particle_release_spacing_m"]), f"{p} particle{'s' if p > 1 else ''} per step"
    if set_name == "conv_solid_mesh":
        nx, ny = (int(v) for v in d["solid_mesh_nx_ny"])
        return 1e3 * math.sqrt(sc["span"] * sc["c_ref"] / (nx * ny)), rf"${nx}\times{ny}$ elements"
    raise KeyError(set_name)


def levels(data: dict, set_name: str) -> list[tuple[Any, float, str]]:
    """Completed cases of a set, coarse to fine, with (case, x, label)."""
    cases = [c for c in data[set_name][0] if c.complete and c.series]
    lv = [(c, *level(set_name, c)) for c in cases]
    return sorted(lv, key=lambda t: -t[1])


def incomplete(data: dict, set_name: str) -> list[str]:
    return [f"{set_name}/{c.name} ({c.status})" for c in data[set_name][0] if not c.complete]


def baseline_case(data: dict):
    s, name = BASELINE
    for c in data.get(s, ([],))[0]:
        if c.name == name and c.complete:
            return c
    return None


# --------------------------------------------------------------------------
# style helpers
# --------------------------------------------------------------------------
def _new(size=FIGSIZE):
    MF._style()
    return plt.subplots(figsize=size, layout="constrained")


def _shades(n: int) -> list[tuple[Any, str]]:
    """Light (coarse) to dark (fine) and dotted, dash-dot, dashed, solid (the last n)."""
    cols = [plt.get_cmap("Blues")(0.35 + 0.65 * i / max(1, n - 1)) for i in range(n)]
    return list(zip(cols, [":", "-.", "--", "-"][-n:]))


LOCS = ("upper right", "upper left", "lower right", "lower left", "upper center", "lower center",
        "center right", "center left")


def _legend(fig, ax, grow: Callable | None = None, handles=None, labels=None, tries: int = 12,
            compact: bool = False) -> str:
    """One-column frameless legend inside the axes that touches no line or marker; if none fits,
    ``grow`` enlarges the axis range and the search repeats. ``compact``: tighter spacing (same font)."""
    kw = dict(ncol=1, frameon=False, handlelength=2.0 if compact else 2.3, handletextpad=0.5,
              labelspacing=0.2 if compact else 0.3, borderaxespad=0.3 if compact else 0.4)
    for _ in range(tries):
        for loc in LOCS:
            leg = ax.legend(handles, labels, loc=loc, **kw) if handles else ax.legend(loc=loc, **kw)
            if not MF._overlaps(fig, ax, leg):
                return loc
            leg.remove()
        if grow is None:
            break
        grow(ax)
    (ax.legend(handles, labels, loc="upper right", **kw) if handles else ax.legend(loc="upper right", **kw))
    return "upper right (FORCED, overlaps data)"


def _grow_top(frac: float = 0.08) -> Callable:
    def g(ax):
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + frac * (hi - lo))
    return g


def _pad_y(ax, ys: list[np.ndarray], frac: float = 0.05) -> None:
    v = np.concatenate([np.asarray(y, float) for y in ys])
    v = v[np.isfinite(v)]
    lo, hi = v.min(), v.max()
    ax.set_ylim(lo - frac * (hi - lo), hi + frac * (hi - lo))


def WINDOW_PATCH() -> Patch:
    """Legend swatch of the shaded averaging window, outlined so it shows on the grey too."""
    return Patch(facecolor="0.9", edgecolor="0.55", lw=0.5)


def _window(meta: dict) -> tuple[float, float]:
    return tuple(float(v) for v in meta["mean_window_tstar"])


def _t_end(c) -> float:
    return float(c.series["scales"]["T"] * c.series["scales"]["vinf"] / c.series["scales"]["c_ref"])


# --------------------------------------------------------------------------
# history figures
# --------------------------------------------------------------------------
def baseline_tip(data: dict, out: Path):
    c = baseline_case(data)
    if c is None:
        return None, f"baseline case {'/'.join(BASELINE)} not completed", ""
    meta = data[BASELINE[0]][1]
    s = c.series
    fig, ax = _new()
    w = _window(meta)
    ax.axvspan(*w, color="0.9", lw=0, zorder=0)
    ax.plot(s["tip_tstar"], 1e3 * s["tip_sstar"], color="#0072B2", lw=LW, label="tip deflection", zorder=3)
    t0, t1 = float(meta["fit_start_tstar"]), _t_end(c)
    ax.plot([t0, t1], [1e3 * c.scalars["s_inf"]] * 2, color="k", lw=0.6, ls=":", zorder=4,
            label=r"fitted static deflection $s^*_\infty$")
    ax.set_xlim(0, t1)
    _pad_y(ax, [1e3 * s["tip_sstar"]])
    ax.set_xlabel(T_LABEL)
    ax.set_ylabel(S_LABEL)
    h, lab = ax.get_legend_handles_labels()
    loc = _legend(fig, ax, _grow_top(), h + [WINDOW_PATCH()], lab + ["averaging window"])
    return MF._save(fig, out, "sweep_baseline_tip"), "", loc


def baseline_cl(data: dict, out: Path):
    c = baseline_case(data)
    if c is None:
        return None, f"baseline case {'/'.join(BASELINE)} not completed", ""
    meta = data[BASELINE[0]][1]
    s = c.series
    fig, ax = _new()
    ax.axvspan(*_window(meta), color="0.9", lw=0, zorder=0)
    ax.plot(s["aero_tstar"], s["cl"], color="#0072B2", lw=LW, label="lift coefficient", zorder=3)
    ax.set_xlim(0, _t_end(c))
    _pad_y(ax, [s["cl"]])
    ax.set_xlabel(T_LABEL)
    ax.set_ylabel(r"$C_L$")
    h, lab = ax.get_legend_handles_labels()
    loc = _legend(fig, ax, _grow_top(), h + [WINDOW_PATCH()], lab + ["averaging window"])
    return MF._save(fig, out, "sweep_baseline_cl"), "", loc


def _levels_history(data: dict, set_name: str, out: Path, name: str, key_t: str, key_y: str, scale: float,
                    ylabel: str, window_only: bool, size, min_levels: int):
    if set_name not in data:
        return None, f"set {set_name} not loaded", ""
    bad = incomplete(data, set_name)
    if bad:
        return None, "not completed: " + ", ".join(bad), ""
    lv = levels(data, set_name)
    if len(lv) < min_levels:
        return None, f"{len(lv)} completed levels", ""
    meta = data[set_name][1]
    w = _window(meta)
    fig, ax = _new(size)
    ys = []
    for (c, _, lab), (col, ls) in zip(lv, _shades(len(lv))):
        t, y = c.series[key_t], scale * c.series[key_y]
        if window_only:
            m = (t >= w[0] - 1e-9) & (t <= w[1] + 1e-9)
            t, y = t[m], y[m]
        ax.plot(t, y, color=col, ls=ls, lw=LW, label=lab)
        ys.append(y)
    ax.set_xlim(*(w if window_only else (0.0, max(_t_end(c) for c, _, _ in lv))))
    _pad_y(ax, ys)
    ax.set_xlabel(T_LABEL)
    ax.set_ylabel(ylabel)
    loc = _legend(fig, ax, _grow_top())
    return MF._save(fig, out, name), "", loc


def nspan_tip(data, out):
    return _levels_history(data, "conv_nspan", out, "sweep_nspan_tip", "tip_tstar", "tip_sstar", 1e3, S_LABEL,
                           True, FIGSIZE_NSPAN, 2)


def nspan_cl(data, out):
    return _levels_history(data, "conv_nspan", out, "sweep_nspan_cl", "aero_tstar", "cl", 1.0, r"$C_L$",
                           True, FIGSIZE_NSPAN, 2)


def nspan_sectional_cl(data, out):
    set_name = "conv_nspan"
    if set_name not in data:
        return None, f"set {set_name} not loaded", ""
    bad = incomplete(data, set_name)
    if bad:
        return None, "not completed: " + ", ".join(bad), ""
    lv = [t for t in levels(data, set_name) if "stations" in t[0].series]
    if len(lv) < 2:
        return None, "fewer than 2 levels with station loads", ""
    w = _window(data[set_name][1])
    fig, ax = _new(FIGSIZE_NSPAN)
    ys = []
    for (c, _, lab), (col, ls) in zip(lv, _shades(len(lv))):
        prof = sectional_profile(c, w)
        tip = prof["y_b"] >= 0.7 - 1e-9
        ax.plot(prof["y_b"][tip], prof["cl"][tip], color=col, ls=ls, lw=LW, label=lab)
        ys.append(prof["cl"][tip])
    ax.set_xlim(0.7, 1.0)
    ax.xaxis.set_major_locator(mt.MultipleLocator(0.1))
    _pad_y(ax, ys)
    ax.set_xlabel(r"$y/b$")
    ax.set_ylabel(r"$\overline{C}_l$")
    loc = _legend(fig, ax, _grow_top())
    return MF._save(fig, out, "sweep_nspan_sectional_cl"), "", loc


def sectional_profile(c, w: tuple[float, float]) -> pd.DataFrame:
    """Time mean of the station lift coefficient over the averaging window (as the former figA2)."""
    st = c.series["stations"]
    sub = st[(st["tstar"] >= w[0]) & (st["tstar"] <= w[1] + 1e-9)]
    prof = sub.groupby("station").agg(y=("y_cp_m", "mean"), cl=("cl_section", "mean")).sort_values("y")
    return pd.DataFrame({"y_b": prof["y"].to_numpy() / c.series["scales"]["span"], "cl": prof["cl"].to_numpy()})


def dt_tip(data, out):
    return _levels_history(data, "conv_dt", out, "sweep_dt_tip", "tip_tstar", "tip_sstar", 1e3, S_LABEL,
                           False, FIGSIZE, 2)


def pps_tip(data, out):
    return _levels_history(data, "conv_pps", out, "sweep_pps_tip", "tip_tstar", "tip_sstar", 1e3, S_LABEL,
                           False, FIGSIZE, 2)


# --------------------------------------------------------------------------
# error figures
# --------------------------------------------------------------------------
def errors(data: dict, set_name: str) -> pd.DataFrame:
    """|f_h - f_ext| / |f_ext| per completed level and quantity (f_ext of convergence_table)."""
    cases, meta, ct = data[set_name]
    rows = []
    for c, x, lab in levels(data, set_name):
        for q in QUANT:
            r = ct[ct.qoi == q]
            fe = float(r["f_ext"].iloc[0]) if not r.empty and "f_ext" in r else float("nan")
            f = float(c.scalars.get(q, np.nan))
            rows.append({"set": set_name, "case": c.name, "label": lab, "x": x, "qoi": q, "f": f, "f_ext": fe,
                         "rel_err": abs(f - fe) / abs(fe) if np.isfinite(fe) and fe else float("nan"),
                         "convergence": str(r["convergence"].iloc[0]) if not r.empty and "convergence" in r else ""})
    return pd.DataFrame(rows)


def _error_figure(data: dict, set_name: str, out: Path, name: str):
    if set_name not in data:
        return None, f"set {set_name} not loaded", ""
    bad = incomplete(data, set_name)
    if bad:
        return None, "not completed: " + ", ".join(bad), ""
    e = errors(data, set_name)
    if e.empty or not np.isfinite(e.rel_err).any():
        return None, "no Richardson extrapolate (fewer than three levels)", ""
    fig, ax = _new()
    curves, notes = [], []
    for q, (col, mk, lab) in QUANT.items():
        d = e[e.qoi == q]
        x, y = MF._clean(d.x, d.rel_err)
        if len(x) == 0:
            notes.append(f"{q}: no extrapolate")
            continue
        out_of_range = ((y < ERR_YLIM[0]) | (y > ERR_YLIM[1])).sum()
        if out_of_range:
            notes.append(f"{q}: {out_of_range} point(s) outside {ERR_YLIM}")
        osc = d.convergence.iloc[0] == "oscillatory"
        ms = MS * (0.9 if mk == "D" else 1.0)
        ax.plot(x, y, ls="-", color=col, lw=LW, marker=mk, ms=ms, mec=col, mew=0.8 if osc else 0.6,
                mfc="white" if osc else col, label=lab, zorder=3, clip_on=False)
        curves.append((x, y))
    p = float(data[set_name][1]["formal_order"])
    MF._slope(ax, *MF._lowest(curves), p)
    lv = sorted(e.x.unique())
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(mt.FixedLocator(lv))
    ax.xaxis.set_major_formatter(mt.FixedFormatter([f"{v:.3g}" for v in lv]))
    ax.xaxis.set_minor_locator(mt.NullLocator())
    pad = (lv[-1] / lv[0]) ** 0.06
    ax.set_xlim(lv[0] / pad, lv[-1] * pad)
    ax.set_ylim(*ERR_YLIM)
    ax.yaxis.set_major_locator(mt.LogLocator(base=10, subs=(1.0,), numticks=20))
    ax.yaxis.set_major_formatter(mt.LogFormatterMathtext(base=10))
    ax.yaxis.set_minor_locator(mt.LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=20))
    ax.yaxis.set_minor_formatter(mt.NullFormatter())
    ax.set_xlabel(X_LABEL[set_name])
    ax.set_ylabel("relative error")
    loc = _legend(fig, ax, None, compact=True)
    return MF._save(fig, out, name), "; ".join(notes), loc


def error_dt(data, out):
    return _error_figure(data, "conv_dt", out, "sweep_error_dt")


def error_nspan(data, out):
    return _error_figure(data, "conv_nspan", out, "sweep_error_nspan")


def error_pps(data, out):
    return _error_figure(data, "conv_pps", out, "sweep_error_pps")


def error_mesh(data, out):
    return _error_figure(data, "conv_solid_mesh", out, "sweep_error_mesh")


FIGURES: dict[str, Callable] = {
    "sweep_baseline_tip": baseline_tip, "sweep_baseline_cl": baseline_cl,
    "sweep_nspan_tip": nspan_tip, "sweep_nspan_cl": nspan_cl, "sweep_nspan_sectional_cl": nspan_sectional_cl,
    "sweep_dt_tip": dt_tip, "sweep_pps_tip": pps_tip,
    "sweep_error_dt": error_dt, "sweep_error_nspan": error_nspan, "sweep_error_pps": error_pps,
    "sweep_error_mesh": error_mesh,
}


def make_all(data: dict, out: Path, verbose: bool = True) -> dict[str, tuple[Path | None, str]]:
    """Draw the eleven figures; {name: (pdf or None, note)}. A figure whose data are missing is skipped."""
    res = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for name, fn in FIGURES.items():
            try:
                pdf, note, loc = fn(data, out)
            except (KeyError, ValueError, IndexError) as exc:
                pdf, note, loc = None, f"{type(exc).__name__}: {exc}", ""
            if pdf is not None and "FORCED" in loc:
                note = (note + "; " if note else "") + "legend overlaps data"
            res[name] = (pdf, note)
            if verbose:
                print(f"[{'ok' if pdf else 'skip'}] {name}: {pdf if pdf else note}"
                      + (f"  (legend {loc}{'; ' + note if note and pdf else ''})" if pdf else ""))
    return res


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------
TAB_QOIS = ("CL_mean", "CD_mean", "s_mean", "f1_Hz")
TAB_TEX = {"CL_mean": r"$\overline{C}_L$", "CD_mean": r"$\overline{C}_D$",
           "s_mean": r"$\overline{s}_\mathrm{tip}$", "f1_Hz": r"$f_1$"}


def _sci(v: float, d: int = 2) -> str:
    """Number for a table cell: fixed for 1e-2 <= |v| < 1e3, else a x 10^n."""
    if not np.isfinite(v):
        return "--"
    if v == 0 or 1e-2 <= abs(v) < 1e3:
        return f"{v:.{d + 1}g}" if abs(v) < 1 else f"{v:.{d}f}"
    m, n = f"{v:.{d - 1}e}".split("e")
    return rf"${m}\times10^{{{int(n)}}}$"


def convergence_rows(data: dict) -> pd.DataFrame:
    rows = []
    for s in SETS:
        if s not in data:
            continue
        ct = data[s][2]
        for q in TAB_QOIS:
            r = ct[ct.qoi == q]
            if r.empty or r["n_levels"].iloc[0] < 3:
                continue
            r = r.iloc[0]
            rows.append({"set": s, "qoi": q, "p_obs": r.get("p_obs", np.nan), "p_used_formal": bool(r["p_used_formal"]),
                         "formal_order": data[s][1]["formal_order"], "convergence": r["convergence"],
                         "f_ext": r["f_ext"], "gci_fine_pct": r["gci_fine_pct"]})
    return pd.DataFrame(rows)


def table_convergence(data: dict, path: Path) -> Path | None:
    t = convergence_rows(data)
    if t.empty:
        return None
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Observed order $p$ and GCI$_\mathrm{fine}$ ($F_s=1.25$, three finest levels, ratio $r=2$; "
             r"Celik et al.\ 2008) of the time-averaged lift and drag coefficients, mean tip deflection and first "
             r"structural frequency for each refined quantity, the others at Table~3. ``formal'': the convergence is "
             r"oscillatory and the formal order (1 for $\Delta t$ and $N_\mathrm{span}$, 2 for the particles per step "
             r"and the plate mesh) is used for the extrapolate and the GCI. "
             r"${}^\dagger$: the differences grow under refinement (divergent ratio) at the level of round-off of "
             r"the time mean. Means over $t^*\in[40,66.7]$.}",
             r"\label{tab:sweep_convergence}",
             r"\begin{tabular}{l" + "cc" * len(TAB_QOIS) + "}", r"\toprule",
             "Refined quantity & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{TAB_TEX[q]}}}" for q in TAB_QOIS) + r" \\",
             "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(TAB_QOIS))),
             " & " + " & ".join([r"$p$ & GCI$_\mathrm{fine}$ [\%]"] * len(TAB_QOIS)) + r" \\", r"\midrule"]
    for s in SETS:
        sub = t[t.set == s].set_index("qoi")
        if sub.empty:
            continue
        cells = []
        for q in TAB_QOIS:
            if q not in sub.index:
                cells += ["--", "--"]
                continue
            r = sub.loc[q]
            p = "formal" if r.p_used_formal else f"{r.p_obs:.2f}" + (r"${}^\dagger$" if r.convergence == "divergent" else "")
            cells += [p, _sci(float(r.gci_fine_pct), 2)]
        lines.append(f"{ROW_TITLE[s]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    t.to_csv(path.with_suffix(".csv"), index=False)
    return path


BASE_QOIS = ("CL_mean", "CD_mean", "s_mean")


def _signed(v: float) -> str:
    """Signed percentage: +0.123 for |v| >= 0.01, else +3.1 x 10^-4."""
    if not np.isfinite(v):
        return "--"
    if abs(v) >= 1e-2:
        return f"${v:+.3f}$"
    m, n = f"{v:+.1e}".split("e")
    return rf"${m}\times10^{{{int(n)}}}$"


def baseline_rows(data: dict) -> pd.DataFrame:
    rows = []
    for s in SETS:
        if s not in data:
            continue
        cases, _, ct = data[s]
        base = [c for c in cases if c.name in ("/".join(BASELINE), BASELINE[1]) and c.complete]
        if not base:
            continue
        for q in BASE_QOIS:
            r = ct[ct.qoi == q]
            if r.empty or not np.isfinite(r["f_ext"].iloc[0]):
                continue
            fe, fb = float(r["f_ext"].iloc[0]), float(base[0].scalars[q])
            rows.append({"set": s, "qoi": q, "f_baseline": fb, "f_ext": fe, "rel_diff_pct": 100 * (fb - fe) / abs(fe),
                         "p_used_formal": bool(r["p_used_formal"].iloc[0])})
    return pd.DataFrame(rows)


def table_baseline(data: dict, path: Path) -> Path | None:
    t = baseline_rows(data)
    if t.empty:
        return None
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Relative difference $(f_\mathrm{Table\,3}-f_\mathrm{ext})/|f_\mathrm{ext}|$ [\%] between the "
             r"Table~3 level ($\Delta t=1$\,ms, $N_\mathrm{span}=80$, 1 particle per step, $50\times150$ elements) and "
             r"the Richardson extrapolate of each refinement study.}",
             r"\label{tab:sweep_baseline_error}",
             r"\begin{tabular}{l" + "c" * len(BASE_QOIS) + "}", r"\toprule",
             "Refined quantity & " + " & ".join(TAB_TEX[q] for q in BASE_QOIS) + r" \\", r"\midrule"]
    for s in SETS:
        sub = t[t.set == s].set_index("qoi")
        if sub.empty:
            continue
        cells = []
        for q in BASE_QOIS:
            v = float(sub.loc[q, "rel_diff_pct"]) if q in sub.index else float("nan")
            cells.append(_signed(v))
        lines.append(f"{ROW_TITLE[s]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    t.to_csv(path.with_suffix(".csv"), index=False)
    return path


def make_tables(data: dict, tab: Path) -> dict[str, Path | None]:
    return {"tabA1_convergence": table_convergence(data, tab / "tabA1_convergence.tex"),
            "tabA1b_baseline_error": table_baseline(data, tab / "tabA1b_baseline_error.tex")}


# --------------------------------------------------------------------------
# printed summaries
# --------------------------------------------------------------------------
def print_baseline(data: dict) -> None:
    c = baseline_case(data)
    if c is None:
        print("baseline case missing")
        return
    sc = c.scalars
    print(f"Baseline {'/'.join(BASELINE)} (means over t* in [{sc['window_a_tstar']:.2f}, {sc['window_b_tstar']:.2f}], "
          f"{sc['window_periods']:.0f} fitted periods ending at the end of the run; set window "
          f"{data[BASELINE[0]][1]['mean_window_tstar']}; fit for t* >= {data[BASELINE[0]][1]['fit_start_tstar']})")
    for k, lab in (("CL_mean", "mean C_L"), ("CD_mean", "mean C_D"), ("s_mean", "mean s*"), ("s_inf", "fitted s*_inf"),
                   ("f1_Hz", "f_1 [Hz]"), ("log_dec", "log decrement"), ("fit_r2", "fit R^2")):
        print(f"  {lab:15s} {sc[k]:.6g}")


def print_levels(data: dict) -> None:
    pd.set_option("display.width", 200)
    for s in SETS:
        if s not in data:
            continue
        e = errors(data, s)
        w = e.pivot_table(index=["x", "label"], columns="qoi", values="f", sort=False)[list(QUANT)]
        r = e.pivot_table(index=["x", "label"], columns="qoi", values="rel_err", sort=False)[list(QUANT)]
        print(f"--- {s}: time-mean values per level (coarse to fine) and f_ext")
        print(w.to_string(float_format=lambda v: f"{v:.7g}"))
        print("  f_ext: " + ", ".join(f"{q} {e[e.qoi == q].f_ext.iloc[0]:.7g} ({e[e.qoi == q].convergence.iloc[0]})"
                                     for q in QUANT))
        print("  relative error:")
        print(r.to_string(float_format=lambda v: f"{v:.3e}"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=PS / "results")
    ap.add_argument("--out", type=Path, default=HERE / "figures" / "sweeps")
    ap.add_argument("--tables", type=Path, default=HERE / "tables")
    a = ap.parse_args(argv)
    data = load(results=a.results)
    print_baseline(data)
    print_levels(data)
    make_all(data, a.out)
    for name, p in make_tables(data, a.tables).items():
        print(f"\n[{'ok' if p else 'skip'}] {name}: {p}")
        if p:
            print(p.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

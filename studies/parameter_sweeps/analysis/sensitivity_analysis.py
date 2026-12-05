#!/usr/bin/env python3
"""Appendix A.1 sensitivity / convergence analysis (Figs. 6-9 + observed order / GCI).

Reads ``results/<set>/<case>/`` written by ``../common/run_study.py`` for the sets
of ``cases.yaml`` and writes

* ``figures/<set>/tip_history.pdf``         s_tip/c_ref vs t U/c_ref, all cases (Fig. 6, overlay)
* ``figures/<set>/tip_history_panels.pdf``  one panel per case (Fig. 6 layout)
* ``figures/<set>/aero.pdf``                C_L(t), C_D(t), time-mean C_l(y/b), C_d(y/b) (Figs. 7-9)
* ``figures/<set>/convergence.pdf``         |f_h - f_ext| vs h, log-log, formal slope (convergence sets)
* ``figures/<set>/qoi_vs_parameter.pdf``    scalar QoIs vs the swept parameter (sweep sets)
* ``tables/<set>_qoi.{csv,tex}``            scalar QoIs of every case
* ``tables/<set>_gci.{csv,tex}``            observed order, Richardson extrapolate, GCI_fine,
                                            asymptotic-range ratio (convergence sets)
* ``tables/<set>_history_norms.csv``        L2/Linf differences of s*(t*) and C_L(t*) histories
                                            against the finest level (audit F27)
* ``tables/run_summary.csv``                status, steps done, wall time, particles of every case

Scalar quantities of interest (QoIs), t* = t U/c_ref, s* = s_tip/c_ref:

* ``CL_mean``, ``CD_mean``: time means of the wind-axis C_L, C_D (coupling_history.csv
  ``cl``/``cd`` at ``fluid_time_s``) over the set's ``mean_window_tstar``;
* ``CMr_mean``: aerodynamic root bending moment coefficient 2 M_x/(q S b),
  M_x = sum_i f_z,i y_i over the VLM stations (= C_L for a uniform load);
* ``s_mean``: window mean of the tip deflection w (solid_state_history.csv
  ``tip_w_displacement`` at the 3/4-chord tip point, the paper's s_tip);
* ``s_inf``, ``f1_Hz``, ``log_dec``: static deflection, damped frequency and logarithmic
  decrement of the impulsive-start response from a least-squares fit
  s*(t) = s_inf + exp(-sigma t)(a cos w t + b sin w t) for t* >= fit_start_tstar
  (variable projection; the linear coefficients are solved exactly for each
  (sigma, w)).  log_dec = 2 pi sigma / w.
* ``s_peak``: first maximum of s* (transient overshoot).

Only the current output columns are read (coupling/varflexi.py CSV_COLUMNS,
solid/structural_solver.py solid_state_history.csv, fluid/src/execute.jl station
history).  Cases that are missing, running or failed are reported and skipped
for scalars; their partial histories are still drawn (dashed) when present.

Usage (from the study folder; ``./run.sh --analyse-only`` runs this):

    python analysis/sensitivity_analysis.py                    # every set with results
    python analysis/sensitivity_analysis.py --sets smoke,conv_dt
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

STUDY_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY_DIR.parent / "common"))
os.environ.setdefault("MPLCONFIGDIR", str(Path(os.environ.get("TMPDIR", "/tmp")) / "matplotlib"))

import matplotlib  # noqa: E402

if "ipykernel" not in sys.modules:
    matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401

import varflexi_post as vp  # noqa: E402
from run_case import sanitize_name  # noqa: E402

QOIS: dict[str, dict[str, str]] = {
    "CL_mean": {"tex": r"$\overline{C}_L$", "unit": ""},
    "CD_mean": {"tex": r"$\overline{C}_D$", "unit": ""},
    "CMr_mean": {"tex": r"$\overline{C}_{M,r}$", "unit": ""},
    "s_mean": {"tex": r"$\overline{s}^*_\mathrm{tip}$", "unit": ""},
    "s_inf": {"tex": r"$s^*_{\infty}$", "unit": ""},
    "f1_Hz": {"tex": r"$f_1$", "unit": "Hz"},
    "log_dec": {"tex": r"$\delta$", "unit": ""},
}
EXTRA_SCALARS = ["s_peak", "fit_r2", "fit_cycles", "window_periods", "window_a_tstar", "window_b_tstar"]


# --------------------------------------------------------------------------
# Spec and loading
# --------------------------------------------------------------------------
def load_spec(path: Path = STUDY_DIR / "cases.yaml") -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def set_meta(spec: dict[str, Any], set_name: str) -> dict[str, Any]:
    body = spec["sets"][set_name]
    meta = {"kind": "sweep", "parameter": set_name, "h_label": "h", "formal_order": None,
            "mean_window_tstar": None, "fit_start_tstar": 5.0}
    meta.update(body.get("analysis") or {})
    meta["description"] = body.get("description", "")
    return meta


@dataclass
class CaseData:
    set_name: str
    name: str
    spec: dict[str, Any]
    case: vp.Case | None
    status: str
    label: str
    h: float = float("nan")
    x: float = float("nan")
    gci_triplet: bool = True
    series: dict[str, Any] = field(default_factory=dict)
    scalars: dict[str, float] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        return self.status == "completed"


def load_set_cases(spec: dict[str, Any], set_name: str, results_root: Path) -> list[CaseData]:
    out = []
    for c in spec["sets"][set_name]["cases"]:
        notes = c.get("notes") or {}
        run_dir = results_root / sanitize_name(set_name) / sanitize_name(c["name"])
        case = None
        status = "missing"
        if (run_dir / "run_manifest.yaml").exists():
            case = vp.load_case(run_dir)
            status = case.status
        out.append(CaseData(
            set_name=set_name, name=c["name"], spec=c, case=case, status=status,
            label=str(notes.get("label", c["name"])),
            h=float(notes.get("h", float("nan"))),
            x=float(notes.get("x", notes.get("h", float("nan")))),
            gci_triplet=bool(notes.get("gci_triplet", True)),
        ))
    # cases run once in another set and shared with this one (analysis.reuse)
    for r in (spec["sets"][set_name].get("analysis") or {}).get("reuse", []) or []:
        src_set, src_case = str(r["case"]).split("/", 1)
        run_dir = results_root / sanitize_name(src_set) / sanitize_name(src_case)
        case = vp.load_case(run_dir) if (run_dir / "run_manifest.yaml").exists() else None
        out.append(CaseData(
            set_name=set_name, name=f"{src_set}/{src_case}", spec={"name": src_case}, case=case,
            status=case.status if case is not None else f"missing (run set {src_set})",
            label=str(r.get("label", src_case)), h=float(r.get("h", float("nan"))),
            x=float(r.get("x", r.get("h", float("nan")))), gci_triplet=bool(r.get("gci_triplet", True)),
        ))
    if all(np.isfinite(c.h) for c in out):
        out.sort(key=lambda c: -c.h)            # coarse -> fine
    elif all(np.isfinite(c.x) for c in out):
        out.sort(key=lambda c: c.x)
    return out


# --------------------------------------------------------------------------
# Series
# --------------------------------------------------------------------------
def case_scales(case: vp.Case) -> dict[str, float]:
    span = float(case.cfg("solid", "span"))
    rho = float(case.cfg("fluid", "rho"))
    return {"c_ref": case.c_ref, "vinf": case.vinf, "span": span, "dt": case.dt,
            "q": 0.5 * rho * case.vinf ** 2, "S": span * case.c_ref,
            "T": float(case.cfg("coupling", "total_time"))}


def build_series(cd: CaseData) -> None:
    case = cd.case
    if case is None:
        return
    sc = case_scales(case)
    tscale = sc["vinf"] / sc["c_ref"]
    s: dict[str, Any] = {"scales": sc}
    st = case.solid_state
    if st is not None and {"time_s", "tip_w_displacement"} <= set(st.columns):
        st = st[np.isfinite(st["tip_w_displacement"])]
        s["tip_t"] = st["time_s"].to_numpy(float)
        s["tip_w"] = st["tip_w_displacement"].to_numpy(float)
    elif case.solid is not None and {"time", "u_tip"} <= set(case.solid.columns):
        s["tip_t"] = case.solid["time"].to_numpy(float)
        s["tip_w"] = case.solid["u_tip"].to_numpy(float)
    if "tip_t" in s:
        # prepend the undeformed initial state
        s["tip_t"] = np.concatenate([[0.0], s["tip_t"]])
        s["tip_w"] = np.concatenate([[0.0], s["tip_w"]])
        s["tip_tstar"] = s["tip_t"] * tscale
        s["tip_sstar"] = s["tip_w"] / sc["c_ref"]
    cp = case.coupling
    if cp is not None and {"fluid_time_s", "cl", "cd"} <= set(cp.columns):
        cp = cp[np.isfinite(cp["fluid_time_s"])]
        s["aero_t"] = cp["fluid_time_s"].to_numpy(float)
        s["aero_tstar"] = s["aero_t"] * tscale
        s["cl"] = cp["cl"].to_numpy(float)
        s["cd"] = cp["cd"].to_numpy(float)
        if "coupler_step_wall_time" in cp:
            s["wall_step"] = cp["coupler_step_wall_time"].to_numpy(float)
        if "particle_count" in cp:
            s["particles"] = cp["particle_count"].to_numpy(float)
    stn = case.stations
    if stn is not None and {"time_s", "station", "y_cp_m", "fz_N", "cl_section", "cd_section"} <= set(stn.columns):
        stn = stn.copy()
        stn["tstar"] = stn["time_s"] * tscale
        s["stations"] = stn
        mom = stn.assign(m=stn["fz_N"] * stn["y_cp_m"]).groupby("time_s", sort=True)["m"].sum()
        s["cmr_t"] = mom.index.to_numpy(float)
        s["cmr_tstar"] = s["cmr_t"] * tscale
        s["cmr"] = 2.0 * mom.to_numpy(float) / (sc["q"] * sc["S"] * sc["span"])
    cd.series = s


# --------------------------------------------------------------------------
# Scalars
# --------------------------------------------------------------------------
def window_mean(t: np.ndarray, y: np.ndarray, window: tuple[float, float], dt_star: float) -> float:
    if t is None or len(t) == 0:
        return float("nan")
    a, b = window
    if np.nanmax(t) < b - 1.01 * dt_star:      # history does not reach the end of the window
        return float("nan")
    m = (t >= a) & (t <= b + 1e-9) & np.isfinite(y)
    if m.sum() < 2:
        return float("nan")
    # trapezoidal time average (uniform samples -> arithmetic mean)
    return float(np.trapezoid(y[m], t[m]) / (t[m][-1] - t[m][0])) if t[m][-1] > t[m][0] else float(np.mean(y[m]))


def _vp_residual(params: np.ndarray, t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sigma, omega = params
    e = np.exp(-sigma * t)
    A = np.column_stack([np.ones_like(t), e * np.cos(omega * t), e * np.sin(omega * t)])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return A @ coef - y, coef


def damped_fit(t: np.ndarray, y: np.ndarray, dt: float) -> dict[str, float]:
    """Fit y = c0 + exp(-sigma t)(a cos wt + b sin wt) (t measured from the window start).

    Returns s_inf (= c0), f [Hz], sigma [1/s], log_dec = 2 pi sigma / w, r2 and the
    number of cycles in the window.  NaN when fewer than 1.5 cycles or 6
    samples per period are available, or the fit does not improve on a constant.
    """
    nan = {"s_inf": float("nan"), "f1_Hz": float("nan"), "sigma": float("nan"),
           "log_dec": float("nan"), "fit_r2": float("nan"), "fit_cycles": float("nan")}
    m = np.isfinite(y)
    t, y = t[m], y[m]
    if len(t) < 12:
        return nan
    t = t - t[0]
    y0 = y - np.mean(y[len(y) // 2:])
    # initial frequency from the zero-padded periodogram of the detrended signal
    n = len(y0)
    nfft = 1 << int(np.ceil(np.log2(16 * n)))
    spec = np.abs(np.fft.rfft((y0 - y0.mean()) * np.hanning(n), nfft))
    freqs = np.fft.rfftfreq(nfft, d=dt)
    band = freqs > 1.0 / (t[-1] if t[-1] > 0 else 1.0)
    if not band.any():
        return nan
    f0 = freqs[band][np.argmax(spec[band])]
    from scipy.optimize import least_squares

    best = None
    for fac in (0.8, 0.9, 1.0, 1.1, 1.25):
        for sig0 in (0.1, 1.0, 5.0):
            x0 = np.array([sig0 * 2 * np.pi * f0 * 0.01, 2 * np.pi * f0 * fac])
            try:
                res = least_squares(lambda p: _vp_residual(p, t, y)[0], x0,
                                    bounds=([-50.0, 2 * np.pi * 0.5 / t[-1]], [np.inf, np.pi / dt]))
            except ValueError:
                continue
            if best is None or res.cost < best.cost:
                best = res
    if best is None:
        return nan
    sigma, omega = best.x
    r, coef = _vp_residual(best.x, t, y)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(r ** 2)) / ss_tot if ss_tot > 0 else float("nan")
    f = omega / (2 * np.pi)
    cycles = f * t[-1]
    if cycles < 1.5 or 1.0 / f < 6 * dt or not (r2 > 0.5):
        out = dict(nan)
        out.update({"fit_r2": r2, "fit_cycles": cycles})
        return out
    return {"s_inf": float(coef[0]), "f1_Hz": float(f), "sigma": float(sigma),
            "log_dec": float(2 * np.pi * sigma / omega), "fit_r2": r2, "fit_cycles": float(cycles)}


def compute_scalars(cd: CaseData, meta: dict[str, Any]) -> None:
    s = cd.series
    out = {k: float("nan") for k in list(QOIS) + EXTRA_SCALARS}
    if not s or not cd.complete:
        cd.scalars = out
        return
    sc = s["scales"]
    dt_star = sc["dt"] * sc["vinf"] / sc["c_ref"]
    t_end = sc["T"] * sc["vinf"] / sc["c_ref"]
    window = meta.get("mean_window_tstar") or [0.5 * t_end, t_end]
    window = (float(window[0]), min(float(window[1]), t_end))
    if "tip_tstar" in s:
        y = s["tip_sstar"]
        if len(y) > 2:
            # first local maximum after the start (transient overshoot)
            dy = np.diff(y)
            idx = np.where((dy[:-1] > 0) & (dy[1:] <= 0))[0]
            out["s_peak"] = float(y[idx[0] + 1]) if len(idx) else float(np.nanmax(y))
        m = s["tip_tstar"] >= float(meta.get("fit_start_tstar", 5.0))
        fit = damped_fit(s["tip_t"][m], y[m], sc["dt"])
        out.update({k: fit[k] for k in ("s_inf", "f1_Hz", "log_dec", "fit_r2", "fit_cycles")})
        # The impulsive-start oscillation is lightly damped and has not decayed in
        # the window: average over an integer number of fitted periods ending at
        # the window end, so the mean is not biased by a partial cycle.
        if np.isfinite(out["f1_Hz"]):
            period = sc["vinf"] / sc["c_ref"] / out["f1_Hz"]
            n_per = math.floor((window[1] - window[0]) / period + 1e-9)
            if n_per >= 1:
                window = (window[1] - n_per * period, window[1])
                out["window_periods"] = float(n_per)
        out["s_mean"] = window_mean(s["tip_tstar"], y, window, dt_star)
    out["window_a_tstar"], out["window_b_tstar"] = window
    if "aero_tstar" in s:
        out["CL_mean"] = window_mean(s["aero_tstar"], s["cl"], window, dt_star)
        out["CD_mean"] = window_mean(s["aero_tstar"], s["cd"], window, dt_star)
    if "cmr_tstar" in s:
        out["CMr_mean"] = window_mean(s["cmr_tstar"], s["cmr"], window, dt_star)
    cd.scalars = out


# --------------------------------------------------------------------------
# Verification arithmetic
# --------------------------------------------------------------------------
def gci_general(f1: float, f2: float, f3: float, r21: float, r32: float,
                fs: float = 1.25, p_formal: float | None = None) -> dict[str, float]:
    """Celik et al. (2008) procedure for possibly non-constant ratios (f1 finest).

    For r21 == r32 this is varflexi_post.gci.  Oscillatory convergence
    (eps32/eps21 < 0) is reported with sign = -1 and, if p_formal is given,
    the formal order is used for the extrapolation (flag p_used_formal).
    """
    if abs(r21 - r32) <= 1e-6 * r21:
        out = vp.gci(f1, f2, f3, r21, fs=fs, p_formal=p_formal)
        e21, e32 = f2 - f1, f3 - f2
        out["convergence"] = _conv_type(e21, e32)
        return out
    e21, e32 = f2 - f1, f3 - f2
    kind = _conv_type(e21, e32)
    p = float("nan")
    if e21 != 0 and e32 != 0:
        sgn = np.sign(e32 / e21)
        p = 1.0
        for _ in range(200):
            q = math.log((r21 ** p - sgn) / (r32 ** p - sgn)) if (r21 ** p - sgn) / (r32 ** p - sgn) > 0 else float("nan")
            p_new = abs(math.log(abs(e32 / e21)) + q) / math.log(r21)
            if not np.isfinite(p_new):
                p = float("nan")
                break
            if abs(p_new - p) < 1e-10:
                p = p_new
                break
            p = p_new
        if sgn < 0:
            p = float("nan")
    used = 0.0
    if not np.isfinite(p):
        if p_formal is None:
            return {"p": float("nan"), "f_ext": float("nan"), "gci_fine": float("nan"),
                    "asymptotic_ratio": float("nan"), "p_used_formal": 0.0, "convergence": kind}
        p, used = float(p_formal), 1.0
    ea21 = abs(e21 / f1) if f1 else float("nan")
    ea32 = abs(e32 / f2) if f2 else float("nan")
    gci21 = fs * ea21 / (r21 ** p - 1.0)
    gci32 = fs * ea32 / (r32 ** p - 1.0)
    return {"p": p, "f_ext": f1 + (f1 - f2) / (r21 ** p - 1.0), "gci_fine": gci21,
            "asymptotic_ratio": gci32 / (r21 ** p * gci21) if gci21 else float("nan"),
            "p_used_formal": used, "convergence": kind}


def _conv_type(e21: float, e32: float) -> str:
    if e21 == 0 or e32 == 0:
        return "exact"
    R = e21 / e32
    if 0 < R < 1:
        return "monotone"
    if R < 0:
        return "oscillatory"
    return "divergent"


def convergence_table(cases: list[CaseData], meta: dict[str, Any]) -> pd.DataFrame:
    """Observed order / Richardson / GCI on the three finest triplet levels per QoI."""
    lev = [c for c in cases if c.complete and np.isfinite(c.h) and c.gci_triplet]
    lev = sorted(lev, key=lambda c: c.h)       # finest first
    rows = []
    for q in QOIS:
        vals = [(c.h, c.scalars.get(q, float("nan"))) for c in lev]
        vals = [(h, f) for h, f in vals if np.isfinite(f)]
        row = {"qoi": q, "n_levels": len(vals)}
        if len(vals) >= 3:
            (h1, f1), (h2, f2), (h3, f3) = vals[:3]
            g = gci_general(f1, f2, f3, h2 / h1, h3 / h2, p_formal=meta.get("formal_order"))
            row.update({"h1": h1, "f1": f1, "f2": f2, "f3": f3, "r21": h2 / h1, "r32": h3 / h2,
                        "p_obs": g["p"] if not g["p_used_formal"] else float("nan"),
                        "f_ext": g["f_ext"], "gci_fine_pct": 100 * g["gci_fine"],
                        "asymptotic_ratio": g["asymptotic_ratio"], "p_used_formal": bool(g["p_used_formal"]),
                        "convergence": g["convergence"]})
            if len(vals) >= 4:
                (h4, f4) = vals[3]
                gc = gci_general(f2, f3, f4, h3 / h2, h4 / h3)
                row["p_obs_coarse"] = gc["p"]
        elif len(vals) == 2:
            (h1, f1), (h2, f2) = vals
            row.update({"h1": h1, "f1": f1, "f2": f2, "r21": h2 / h1, "convergence": "two levels"})
        rows.append(row)
    return pd.DataFrame(rows)


def history_norms(cases: list[CaseData]) -> pd.DataFrame:
    """L2 (RMS) / Linf differences of s*(t*) and C_L(t*) against the finest level (F27)."""
    lev = sorted([c for c in cases if c.complete and np.isfinite(c.h) and c.series], key=lambda c: c.h)
    rows = []
    for key_t, key_y, name in (("tip_tstar", "tip_sstar", "s_tip*"), ("aero_tstar", "cl", "C_L")):
        lev_k = [c for c in lev if key_t in c.series]
        if len(lev_k) < 2:
            continue
        t_hi = min(c.series[key_t][-1] for c in lev_k)
        t_lo = max(c.series[key_t][0] for c in lev_k)
        grid = np.linspace(t_lo, t_hi, 2000)
        ref = np.interp(grid, lev_k[0].series[key_t], lev_k[0].series[key_y])
        prev = None
        for c in lev_k[1:]:
            yi = np.interp(grid, c.series[key_t], c.series[key_y])
            d = yi - ref
            l2 = float(np.sqrt(np.mean(d ** 2)))
            row = {"history": name, "case": c.name, "h": c.h, "L2_vs_finest": l2,
                   "Linf_vs_finest": float(np.max(np.abs(d))), "tstar_window": f"[{grid[0]:.3g}, {grid[-1]:.3g}]"}
            if prev is not None and l2 > 0 and prev[1] > 0:
                row["order_vs_previous"] = math.log(l2 / prev[1]) / math.log(c.h / prev[0])
            prev = (c.h, l2)
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def _style(i: int, cd: CaseData) -> dict[str, Any]:
    return {"color": vp.PALETTE[i % len(vp.PALETTE)], "lw": 0.9,
            "ls": "-" if cd.complete else "--",
            "label": cd.label + ("" if cd.complete else f" ({cd.status})")}


def _window(meta: dict[str, Any], cases: list[CaseData]) -> tuple[float, float] | None:
    w = meta.get("mean_window_tstar")
    return (float(w[0]), float(w[1])) if w else None


def fig_tip(cases: list[CaseData], meta: dict[str, Any], outdir: Path) -> list[Path]:
    drawn = [c for c in cases if "tip_tstar" in c.series]
    if not drawn:
        return []
    paths = []
    fig, ax = plt.subplots(figsize=(vp.SINGLE_COLUMN, 0.7 * vp.SINGLE_COLUMN))
    for i, c in enumerate(cases):
        if "tip_tstar" in c.series:
            ax.plot(c.series["tip_tstar"], c.series["tip_sstar"], **_style(i, c))
    w = _window(meta, cases)
    if w:
        ax.axvspan(*w, color="0.9", zorder=0, lw=0)
    ax.set_xlabel(r"$tU_\infty/c_\mathrm{ref}$")
    ax.set_ylabel(r"$s_\mathrm{tip}/c_\mathrm{ref}$")
    ax.legend(loc="best")
    paths.append(vp.save_diagnostic(fig, outdir / "tip_history"))
    plt.close(fig)

    n = len(drawn)
    fig, axes = plt.subplots(1, n, figsize=(vp.DOUBLE_COLUMN, 0.32 * vp.DOUBLE_COLUMN), sharey=True, squeeze=False)
    for ax, c in zip(axes[0], drawn):
        i = cases.index(c)
        st = _style(i, c)
        ax.plot(c.series["tip_tstar"], c.series["tip_sstar"], color=st["color"], ls=st["ls"], lw=0.8)
        f = c.scalars.get("s_inf", float("nan"))
        if np.isfinite(f):
            ax.axhline(f, color="0.4", lw=0.5, ls=":")
        ax.set_title(st["label"])
        ax.set_xlabel(r"$tU_\infty/c_\mathrm{ref}$")
    axes[0][0].set_ylabel(r"$s_\mathrm{tip}/c_\mathrm{ref}$")
    paths.append(vp.save_diagnostic(fig, outdir / "tip_history_panels"))
    plt.close(fig)
    return paths


def fig_aero(cases: list[CaseData], meta: dict[str, Any], outdir: Path) -> list[Path]:
    if not any("aero_tstar" in c.series for c in cases):
        return []
    fig, axes = plt.subplots(2, 2, figsize=(vp.DOUBLE_COLUMN, 0.62 * vp.DOUBLE_COLUMN))
    w = _window(meta, cases)
    for i, c in enumerate(cases):
        s = c.series
        if "aero_tstar" not in s:
            continue
        st = _style(i, c)
        axes[0, 0].plot(s["aero_tstar"], s["cl"], **st)
        axes[0, 1].plot(s["aero_tstar"], s["cd"], **st)
        if "stations" in s:
            sc = s["scales"]
            t_end = s["stations"]["tstar"].max()
            win = w or (0.5 * t_end, t_end)
            sub = s["stations"][(s["stations"]["tstar"] >= win[0]) & (s["stations"]["tstar"] <= win[1] + 1e-9)]
            if len(sub) == 0:
                continue
            prof = sub.groupby("station").agg(y=("y_cp_m", "mean"), cl=("cl_section", "mean"),
                                              cd=("cd_section", "mean")).sort_values("y")
            eta = prof["y"] / sc["span"]
            kw = dict(color=st["color"], ls=st["ls"], lw=0.9,
                      marker=vp.MARKERS[i % len(vp.MARKERS)] if len(prof) <= 25 else None, ms=2.5)
            axes[1, 0].plot(eta, prof["cl"], **kw)
            axes[1, 1].plot(eta, prof["cd"], **kw)
    for ax in axes[0]:
        ax.set_xlabel(r"$tU_\infty/c_\mathrm{ref}$")
        if w:
            ax.axvspan(*w, color="0.9", zorder=0, lw=0)
    axes[0, 0].set_ylabel(r"$C_L$")
    axes[0, 1].set_ylabel(r"$C_D$")
    for ax in axes[1]:
        ax.set_xlabel(r"$y/b$")
        ax.set_xlim(0, 1)
    axes[1, 0].set_ylabel(r"$\overline{C}_l(y/b)$")
    axes[1, 1].set_ylabel(r"$\overline{C}_d(y/b)$")
    # C_L(t) of an impulsive start has a large first-step spike: limit y to the
    # range after t* = 1 so the converged part is readable (data are not clipped).
    for ax, key in ((axes[0, 0], "cl"), (axes[0, 1], "cd")):
        vals = np.concatenate([c.series[key][c.series["aero_tstar"] >= 1.0] for c in cases
                               if "aero_tstar" in c.series] or [np.array([])])
        vals = vals[np.isfinite(vals)]
        if vals.size:
            lo, hi = np.percentile(vals, [0.5, 99.5])
            pad = 0.08 * (hi - lo if hi > lo else abs(hi) + 1e-12)
            ax.set_ylim(lo - pad, hi + pad)
    for ax, tag in zip(axes.flat, "abcd"):
        ax.text(0.02, 0.95, f"({tag})", transform=ax.transAxes, va="top")
    axes[0, 0].legend(loc="lower right", fontsize=6)
    fig.tight_layout()
    p = vp.save_diagnostic(fig, outdir / "aero")
    plt.close(fig)
    return [p]


def fig_convergence(cases: list[CaseData], table: pd.DataFrame, meta: dict[str, Any], outdir: Path) -> list[Path]:
    qs = [q for q in QOIS if q in set(table.get("qoi", []))]
    usable = []
    for q in qs:
        row = table[table.qoi == q].iloc[0]
        if row.get("n_levels", 0) >= 2:
            usable.append((q, row))
    if not usable:
        return []
    ncol = min(4, len(usable))
    nrow = int(math.ceil(len(usable) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(vp.DOUBLE_COLUMN, 0.26 * vp.DOUBLE_COLUMN * nrow), squeeze=False)
    p_formal = meta.get("formal_order")
    for ax, (q, row) in zip(axes.flat, usable):
        lev = sorted([c for c in cases if c.complete and np.isfinite(c.h)], key=lambda c: c.h)
        h = np.array([c.h for c in lev])
        f = np.array([c.scalars.get(q, np.nan) for c in lev])
        ok = np.isfinite(f)
        h, f = h[ok], f[ok]
        f_ext = row.get("f_ext", np.nan)
        if np.isfinite(f_ext):
            err = np.abs(f - f_ext)
            ylabel = r"$|f_h-f_\mathrm{ext}|$"
            hh, ee = h, err
        else:
            err = np.abs(f[1:] - f[0])
            ylabel = r"$|f_h-f_\mathrm{finest}|$"
            hh, ee = h[1:], err
        pos = ee > 0
        if pos.sum() == 0:
            ax.text(0.5, 0.5, "no differences", transform=ax.transAxes, ha="center")
        else:
            ax.loglog(hh[pos], ee[pos], "o-", color=vp.PALETTE[0], ms=3.5, lw=0.8, label="observed")
            if p_formal:
                href = np.array([hh[pos].min(), hh[pos].max()])
                c0 = ee[pos][np.argmin(hh[pos])] / hh[pos].min() ** p_formal
                ax.loglog(href, c0 * href ** p_formal, "k--", lw=0.6, label=fr"slope {p_formal:g}")
        p_obs = row.get("p_obs", np.nan)
        title = QOIS[q]["tex"]
        if np.isfinite(p_obs):
            title += fr", $p={p_obs:.2f}$"
        elif row.get("convergence"):
            title += f" ({row['convergence']})"
        ax.set_title(title)
        ax.set_xlabel(meta.get("h_label", "h"))
        ax.set_ylabel(ylabel)
        # minor-tick labels of short log ranges overlap at 190 mm width
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.legend(loc="lower right", fontsize=6)
    for ax in list(axes.flat)[len(usable):]:
        ax.axis("off")
    fig.tight_layout()
    p = vp.save_diagnostic(fig, outdir / "convergence")
    plt.close(fig)
    return [p]


def fig_qoi_vs_param(cases: list[CaseData], meta: dict[str, Any], outdir: Path) -> list[Path]:
    lev = [c for c in cases if c.complete and np.isfinite(c.x)]
    if len(lev) < 2:
        return []
    lev = sorted(lev, key=lambda c: c.x)
    qs = [q for q in QOIS if any(np.isfinite(c.scalars.get(q, np.nan)) for c in lev)]
    if not qs:
        return []
    ncol = min(4, len(qs))
    nrow = int(math.ceil(len(qs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(vp.DOUBLE_COLUMN, 0.26 * vp.DOUBLE_COLUMN * nrow), squeeze=False)
    x = np.array([c.x for c in lev])
    for ax, q in zip(axes.flat, qs):
        ax.plot(x, [c.scalars.get(q, np.nan) for c in lev], "o-", color=vp.PALETTE[0], ms=3.5, lw=0.8)
        if x.min() > 0 and x.max() / x.min() > 5:
            ax.set_xscale("log")
        ax.set_xlabel(meta.get("h_label", "parameter"))
        ax.set_ylabel(QOIS[q]["tex"] + (f" [{QOIS[q]['unit']}]" if QOIS[q]["unit"] else ""))
    for ax in list(axes.flat)[len(qs):]:
        ax.axis("off")
    fig.tight_layout()
    p = vp.save_diagnostic(fig, outdir / "qoi_vs_parameter")
    plt.close(fig)
    return [p]


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
def qoi_table(cases: list[CaseData]) -> pd.DataFrame:
    rows = []
    for c in cases:
        row = {"case": c.name, "status": c.status, "h": c.h, "x": c.x}
        if c.case is not None:
            d = c.case.manifest.get("derived", {})
            row.update({"dt_s": d.get("dt_s"), "sigma_vpm_m": d.get("sigma_vpm_m"),
                        "n_span": d.get("n_span"), "nx_ny": "x".join(map(str, d.get("solid_mesh_nx_ny", [])))})
        row.update(c.scalars)
        rows.append(row)
    return pd.DataFrame(rows)


def run_summary(all_cases: list[CaseData]) -> pd.DataFrame:
    rows = []
    for c in all_cases:
        row = {"set": c.set_name, "case": c.name, "status": c.status}
        if c.case is not None:
            m = c.case.manifest
            row["n_steps"] = c.case.cfg("coupling", "n_steps")
            s = c.series
            row["steps_done"] = int(len(s.get("aero_t", [])))
            if "wall_step" in s:
                ws = s["wall_step"][np.isfinite(s["wall_step"])]
                row["step_wall_sum_s"] = float(ws.sum())
                row["step_wall_mean_s"] = float(ws.mean()) if ws.size else float("nan")
                row["step_wall_last_s"] = float(ws[-1]) if ws.size else float("nan")
            if "particles" in s and len(s["particles"]):
                row["final_particles"] = float(s["particles"][-1])
            try:
                t0 = pd.Timestamp(m["created_utc"])
                t1 = pd.Timestamp(m["completed_utc"])
                row["case_wall_s"] = (t1 - t0).total_seconds()
            except (KeyError, ValueError, TypeError):
                row["case_wall_s"] = float("nan")
            sp = c.case.coupling
            if sp is not None and "solid_step_time" in sp:
                row["solid_step_mean_s"] = float(np.nanmean(sp["solid_step_time"]))
            if sp is not None and {"fluid_step_time", "fluid_advance_between_callbacks_time"} <= set(sp.columns):
                row["fluid_step_mean_s"] = float(np.nanmean(sp["fluid_step_time"] + sp["fluid_advance_between_callbacks_time"]))
            row["n_structural_dof"] = c.case.metadata.get("n_structural_dof")
        rows.append(row)
    return pd.DataFrame(rows)


def _latex(df: pd.DataFrame, path: Path, **kw) -> None:
    """varflexi_post.latex_table, with missing values written as '--' (pandas writes NaN)."""
    vp.latex_table(df, path, **kw)
    text = Path(path).read_text()
    Path(path).write_text(re.sub(r"(?<=[&\s])(NaN|nan)(?=\s*(&|\\\\))", "--", text))


def gci_latex(table: pd.DataFrame, set_name: str, meta: dict[str, Any], path: Path) -> None:
    if table.empty or "f1" not in table:
        return
    t = table[table.n_levels >= 3].copy()
    if t.empty:
        return
    out = pd.DataFrame({
        "QoI": [QOIS[q]["tex"] for q in t.qoi],
        "$f_1$": t.f1, "$f_2$": t.f2, "$f_3$": t.f3,
        "$p$": t.p_obs,
        "$f_\\mathrm{ext}$": t.f_ext,
        "GCI$_\\mathrm{fine}$ [\\%]": t.gci_fine_pct,
        "$\\mathrm{GCI}_{32}/(r^p\\mathrm{GCI}_{21})$": t.asymptotic_ratio,
        "type": t.convergence.fillna("") + np.where(t.p_used_formal.fillna(False), " ($p$ formal)", ""),
    })
    for col in out.columns[1:-1]:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    r = t.r21.iloc[0]
    set_tex = set_name.replace("_", r"\_")
    cap = (f"Set \\texttt{{{set_tex}}}: observed order, Richardson extrapolate and "
           f"GCI of the finest level ($F_s=1.25$, $r_{{21}}={r:.3g}$; $f_1$ finest). "
           f"Formal order {meta.get('formal_order')}.")
    _latex(out, path, float_format="%.4g", caption=cap, label=f"tab:{set_name}_gci")


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
def analyse_set(spec: dict[str, Any], set_name: str, results_root: Path, figures: Path, tables: Path,
                verbose: bool = True) -> tuple[list[CaseData], dict[str, Any]]:
    meta = set_meta(spec, set_name)
    cases = load_set_cases(spec, set_name, results_root)
    for c in cases:
        build_series(c)
        compute_scalars(c, meta)
    missing = [f"{c.name} ({c.status})" for c in cases if not c.complete]
    if verbose and missing:
        print(f"[{set_name}] not completed: {', '.join(missing)}")
    outdir = figures / set_name
    made = fig_tip(cases, meta, outdir) + fig_aero(cases, meta, outdir)
    qt = qoi_table(cases)
    tables.mkdir(parents=True, exist_ok=True)
    qt.to_csv(tables / f"{set_name}_qoi.csv", index=False)
    cols = ["case"] + [q for q in QOIS] + ["s_peak"]
    tex = qt[cols].rename(columns={q: QOIS[q]["tex"] for q in QOIS} | {"s_peak": r"$s^*_\mathrm{peak}$"})
    tex["case"] = tex["case"].str.replace("_", r"\_", regex=False)
    _latex(tex, tables / f"{set_name}_qoi.tex", float_format="%.4g",
                   caption=f"Scalar QoIs, set {set_name.replace('_', ' ')}.", label=f"tab:{set_name}_qoi")
    if meta["kind"] == "convergence":
        ct = convergence_table(cases, meta)
        ct.to_csv(tables / f"{set_name}_gci.csv", index=False)
        gci_latex(ct, set_name, meta, tables / f"{set_name}_gci.tex")
        hn = history_norms(cases)
        if not hn.empty:
            hn.to_csv(tables / f"{set_name}_history_norms.csv", index=False)
        made += fig_convergence(cases, ct, meta, outdir)
        if verbose and not ct.empty:
            show = [c for c in ("qoi", "n_levels", "f1", "p_obs", "f_ext", "gci_fine_pct", "asymptotic_ratio", "convergence") if c in ct]
            print(ct[show].to_string(index=False))
    else:
        made += fig_qoi_vs_param(cases, meta, outdir)
    if verbose:
        print(qt[["case", "status"] + list(QOIS)].to_string(index=False))
        for p in [m for m in made if m is not None]:
            print(f"  wrote {p.relative_to(STUDY_DIR) if p.is_relative_to(STUDY_DIR) else p}")
    return cases, meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", default=None, help="comma-separated sets (default: every set with a results/ folder)")
    ap.add_argument("--results-root", default=str(STUDY_DIR / "results"))
    ap.add_argument("--figures", default=str(STUDY_DIR / "figures"))
    ap.add_argument("--tables", default=str(STUDY_DIR / "tables"))
    args = ap.parse_args(argv)
    vp.set_style()
    warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")
    spec = load_spec()
    results_root = Path(args.results_root)
    if args.sets:
        wanted = [s.strip() for s in args.sets.split(",") if s.strip()]
        unknown = [s for s in wanted if s not in spec["sets"]]
        if unknown:
            ap.error(f"unknown set(s) {unknown}")
    else:
        wanted = [s for s in spec["sets"] if (results_root / s).is_dir()]
    if not wanted:
        print(f"No results under {results_root}; run ./run.sh --set <set> first.")
        return 0
    all_cases: list[CaseData] = []
    for s in wanted:
        cases, _ = analyse_set(spec, s, results_root, Path(args.figures), Path(args.tables))
        all_cases += cases
    rs = run_summary(all_cases)
    Path(args.tables).mkdir(parents=True, exist_ok=True)
    rs.to_csv(Path(args.tables) / "run_summary.csv", index=False)
    print(rs.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

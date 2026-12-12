#!/usr/bin/env python3
"""Heathcote et al. (2008) heaving-plate validation: figures and tables (paper Sec. 5).

Reads every completed case under ``results/<set>/<case>/`` (written by
``../common/run_study.py``) and the digitised experimental data in ``data/``, and writes

* ``figures/heathcote_fig3_tip_history_kg182.pdf``  tip s/a_root over two cycles at kG 1.82,
  t/T = 0 at a root top-dead-centre of the fitted root harmonic (audit F21), both plates,
  Heathcote Fig. 4 digitised points as markers (raw data, never a fitted curve: F60),
  GCI band from the ``resolution`` set when it is complete;
* ``figures/heathcote_fig4_amplitude_ratio.pdf``    a_tip/a_root vs kG, both plates (Heathcote Fig. 5a);
* ``figures/heathcote_fig5b_phase_lag.pdf``         tip-root phase lag vs kG (Heathcote Fig. 5b, F20);
* ``figures/heathcote_ramp_independence.pdf``       steady amplitude/phase for T_ramp = 1T, 3T, 5T;
* ``figures/heathcote_legacy_properties.pdf``       paper Table 5 plates with the corrected physics;
* ``figures/heathcote_transient_check.pdf``         full root/tip histories with ramp and fit window;
* ``tables/heathcote_validation_table.tex``         R and lag, simulation vs experiment, errors;
* ``tables/heathcote_resolution_gci.tex``           GCI of R and lag (resolution set);
* ``tables/heathcote_cases_summary.csv``            every analysed case.

Harmonic fits use the known forcing frequency over a window that starts strictly after the
ramp plus a settling time (notes.fit_start_periods of cases.yaml; audit F23), and report the
drift between the last two whole periods. Phase lag = how many degrees the tip
peaks after the root, wrap(phi_tip - phi_root) for y = a0 + R cos(omega t - phi) (F20).

Usage:  python analysis/heathcote_analysis.py [--results results] [--sets smoke fig3_kg182 ...]
"""

from __future__ import annotations

import argparse
import math
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY.parent / "common"))
import varflexi_post as vp  # noqa: E402

DATA = STUDY / "data"
FIG = STUDY / "figures"
TAB = STUDY / "tables"
NON_PRIMARY_SETS = ("legacy_properties", "stability", "stability_confirm", "sphere_sensitivity")
SET_PRIORITY = ["fig3_kg182", "fig4_kg_sweep", "resolution", "ramp", "legacy_properties", "smoke"]
PLATES = ("flexible", "inflexible")
PLATE_LABEL = {"flexible": "Flexible", "inflexible": "Inflexible",
               "legacy_E2.6e10": r"Table 5, $E=2.6\times10^{10}$ Pa",
               "legacy_E3.4e9": r"Table 5, $E=3.4\times10^{9}$ Pa"}
EXP_FILES = {"flexible": "Flexible", "inflexible": "Inflexible", "highly_flexible": "HighFlex"}
T_SETTLE_S = 2.5
OUTPUTS = ("heathcote_fig3_tip_history_kg182", "heathcote_fig4_amplitude_ratio", "heathcote_fig5b_phase_lag",
           "heathcote_ramp_independence", "heathcote_legacy_properties", "heathcote_transient_check",
           "heathcote_validation_table", "heathcote_resolution_gci", "heathcote_cases_summary",
           "heathcote_stability_candidates", "heathcote_sensitivity")   # same rule as make_cases.py, used only when a manifest has no fit window


# --------------------------------------------------------------------------
# Experimental data (digitised Heathcote, Wang & Gursul 2008)
# --------------------------------------------------------------------------
def _xy(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", ndmin=2)


def load_experiment() -> dict[str, dict[str, Any]]:
    """Fig. 4 (t/T, s/a_root), Fig. 5(a) (kG, a_tip/a_root), Fig. 5(b) (kG, lag deg) per plate.

    The Fig. 4 amplitude ratio and lag are harmonic fits of the digitised points with
    the root at top-dead-centre at t/T = 0 (Heathcote's convention); they are reported
    as numbers and never drawn as a curve labelled "experiment" (F60).
    """
    exp: dict[str, dict[str, Any]] = {}
    for plate, tag in EXP_FILES.items():
        e: dict[str, Any] = {}
        for key, fname in (("fig4", f"Fig4_{tag}.csv"), ("fig5a", f"Fig5(a)_{tag}.csv"), ("fig5b", f"Fig5(b)_{tag}.csv")):
            p = DATA / fname
            if p.exists():
                e[key] = _xy(p)
        if "fig4" in e:
            fit = vp.harmonic_fit(e["fig4"][:, 0], e["fig4"][:, 1], 2.0 * math.pi)
            e["fig4_R"] = fit["amplitude"]
            e["fig4_lag_deg"] = vp.wrap_deg(math.degrees(fit["phase_rad"]))
        exp[plate] = e
    return exp


def exp_at_kg(e: dict[str, Any], key: str, kg: float) -> float:
    """Linear interpolation of a Fig. 5 curve at kG (NaN outside the digitised range)."""
    if key not in e:
        return float("nan")
    d = e[key][np.argsort(e[key][:, 0])]
    if kg < d[0, 0] - 0.02 or kg > d[-1, 0] + 0.02:
        return float("nan")
    return float(np.interp(kg, d[:, 0], d[:, 1]))


# --------------------------------------------------------------------------
# Simulated cases
# --------------------------------------------------------------------------
@dataclass
class Result:
    set_name: str
    case: vp.Case
    info: dict[str, Any] = field(default_factory=dict)
    trace: pd.DataFrame | None = None      # two cycles from a root TDC (Fig. 3)
    history: pd.DataFrame | None = None    # full root/tip history

    def __getitem__(self, key: str) -> Any:
        return self.info[key]


def _fit_window_start(case: vp.Case, T: float, ramp: float) -> float:
    notes = case.manifest.get("notes", {}) or {}
    if "fit_start_periods" in notes:
        return float(notes["fit_start_periods"]) * T
    return (ramp + max(1, math.ceil(T_SETTLE_S / T))) * T


def analyse_case(set_name: str, case: vp.Case) -> Result | None:
    st = case.solid_state
    if st is None or "root_w_displacement" not in st.columns:
        print(f"[heathcote] {set_name}/{case.name}: no root/tip history (solid_state_history.csv without root columns); skipped")
        return None
    notes = case.manifest.get("notes", {}) or {}
    f = float(case.cfg("solid", "root_heave_frequency_hz"))
    A = float(case.cfg("solid", "root_heave_amplitude"))
    c, U = case.c_ref, case.vinf
    kg = math.pi * f * c / U
    if "kG" in notes and abs(float(notes["kG"]) - kg) > 1e-6:      # F59: the kG actually run
        raise ValueError(f"{case.name}: notes kG {notes['kG']} != pi f c / U = {kg}")
    T, w = 1.0 / f, 2.0 * math.pi * f
    ramp = float(case.cfg("solid", "root_heave_ramp_periods"))
    t = st["time_s"].to_numpy(float)
    root = st["root_w_displacement"].to_numpy(float)
    tip = st["tip_w_displacement"].to_numpy(float)
    t0_fit = _fit_window_start(case, T, ramp)
    if t0_fit <= ramp * T:
        raise ValueError(f"{case.name}: fit window starts inside the ramp (F23)")
    t_end = float(t[-1])
    n_avail = (t_end - t0_fit) / T
    info: dict[str, Any] = {
        "set": set_name, "case": case.name, "plate": notes.get("plate", "unknown"), "kG": kg,
        "frequency_hz": f, "period_s": T, "a_root_m": A, "ramp_periods": ramp,
        "fit_start_s": t0_fit, "t_end_s": t_end, "fit_periods_available": n_avail,
        "dt_s": case.dt, "n_span": int(case.cfg("fluid", "n_span")),
        "solid_mesh": f"{case.cfg('solid', 'nx')}x{case.cfg('solid', 'ny')}",
        "E_Pa": float(case.cfg("solid", "E")), "added_mass_factor": float(case.cfg("solid", "added_mass_factor", 0.0)),
        "flag": "",
    }
    prescribed = st.get("root_heave_prescribed_m")
    if prescribed is not None:
        info["root_bc_max_error_m"] = float(np.max(np.abs(root - prescribed.to_numpy(float))))
    hist = pd.DataFrame({"t_over_T": t / T, "root": root / A, "tip": tip / A})
    res = Result(set_name, case, info, history=hist)
    if n_avail < 1.0 - 1e-9:
        info["flag"] = "fewer than one period after ramp+settling"
        print(f"[heathcote] {set_name}/{case.name}: only {n_avail:.2f} periods after ramp+settling; no fit")
        return res
    m = t >= t0_fit - 1e-12
    fr = vp.harmonic_fit(t[m], root[m], w)
    ft = vp.harmonic_fit(t[m], tip[m], w)
    info.update({
        "root_amplitude_m": fr["amplitude"], "root_amplitude_error_rel": fr["amplitude"] / A - 1.0,
        "R": ft["amplitude"] / fr["amplitude"],
        "lag_deg": vp.wrap_deg(math.degrees(ft["phase_rad"] - fr["phase_rad"])),
        "tip_mean_over_a": ft["mean"] / A, "tip_fit_rms_residual_rel": ft["rms_residual"] / ft["amplitude"],
    })
    # Stationarity: the last whole period against the one before it (with a one-period window the
    # earlier one is the last settling period; it must lie after the ramp).
    tb = t0_fit + (math.floor(n_avail + 1e-9) - 1) * T
    ta = tb - T
    if ta >= ramp * T - 1e-9:
        h1 = (t >= ta) & (t < tb)
        h2 = (t >= tb) & (t < tb + T)
        if h1.sum() > 4 and h2.sum() > 4:
            r1, t1 = vp.harmonic_fit(t[h1], root[h1], w), vp.harmonic_fit(t[h1], tip[h1], w)
            r2, t2 = vp.harmonic_fit(t[h2], root[h2], w), vp.harmonic_fit(t[h2], tip[h2], w)
            R1, R2 = t1["amplitude"] / r1["amplitude"], t2["amplitude"] / r2["amplitude"]
            L1 = vp.wrap_deg(math.degrees(t1["phase_rad"] - r1["phase_rad"]))
            L2 = vp.wrap_deg(math.degrees(t2["phase_rad"] - r2["phase_rad"]))
            info["R_drift_rel"] = (R2 - R1) / R1
            info["lag_drift_deg"] = vp.wrap_deg(L2 - L1)
    # Loads (coupling history): lift amplitude/phase relative to the root, mean thrust.
    ch = case.coupling
    if ch is not None and {"fluid_time_s", "lift", "axial_force"} <= set(ch.columns):
        tc = ch["fluid_time_s"].to_numpy(float)
        mc = tc >= t0_fit
        if mc.sum() > 4:
            fl = vp.harmonic_fit(tc[mc], ch["lift"].to_numpy(float)[mc], w)
            rho = float(case.cfg("fluid", "rho"))
            span = float(case.cfg("solid", "span"))
            thrust = float(np.mean(ch["axial_force"].to_numpy(float)[mc]))
            info.update({"lift_amplitude_N": fl["amplitude"],
                         "lift_phase_vs_root_deg": vp.wrap_deg(math.degrees(fl["phase_rad"] - fr["phase_rad"])),
                         "mean_thrust_N": thrust, "Ct_mean": thrust / (0.5 * rho * U ** 2 * span * c)})
    # Two cycles from a root top-dead-centre (fitted root harmonic): t_k = (phi_r + 2 pi k) / w.
    k0 = math.ceil((w * t0_fit - fr["phase_rad"]) / (2.0 * math.pi))
    tdc = [(fr["phase_rad"] + 2.0 * math.pi * k) / w for k in range(k0, k0 + 1000)]
    tdc = [x for x in tdc if t0_fit - 1e-12 <= x <= t_end]
    full = [x for x in tdc if x + 2.0 * T <= t_end + 1e-9]
    t_ref = full[-1] if full else (tdc[0] if tdc else t0_fit)
    if not full:
        info["flag"] = (info["flag"] + "; " if info["flag"] else "") + "Fig. 3 window shorter than 2 periods"
    mt = (t >= t_ref - 1e-12) & (t <= t_ref + 2.0 * T + 1e-9)
    res.trace = pd.DataFrame({"tau": (t[mt] - t_ref) / T, "root": root[mt] / A, "tip": tip[mt] / A})
    info["tdc_time_s"] = t_ref
    info["tip_harmonic"] = (ft["mean"] / A, info["R"], math.radians(info["lag_deg"]))
    return res


def collect(results_root: Path, sets: list[str] | None) -> list[Result]:
    out: list[Result] = []
    if not results_root.exists():
        print(f"[heathcote] no results in {results_root}")
        return out
    for set_dir in sorted(p for p in results_root.iterdir() if p.is_dir()):
        if sets and set_dir.name not in sets:
            continue
        for case in vp.load_set(set_dir):
            r = analyse_case(set_dir.name, case)
            if r is not None:
                out.append(r)
    return out


def _rank(r: Result) -> tuple:
    s = SET_PRIORITY.index(r.set_name) if r.set_name in SET_PRIORITY else len(SET_PRIORITY)
    # Prefer the paper ramp (3T) and the baseline resolution within a set.
    return (s, abs(r["ramp_periods"] - 3.0), 0 if "coarse" not in r["case"] and "fine" not in r["case"] else 1, r["case"])


def primary(results: list[Result], plate: str, kg: float | None = None) -> list[Result]:
    """One fitted case per (plate, kG): the highest-priority set, paper ramp, baseline resolution."""
    best: dict[float, Result] = {}
    for r in results:
        if r["plate"] != plate or "R" not in r.info or r.set_name in NON_PRIMARY_SETS:
            continue
        if kg is not None and abs(r["kG"] - kg) > 1e-6:
            continue
        key = round(r["kG"], 4)
        if key not in best or _rank(r) < _rank(best[key]):
            best[key] = r
    return [best[k] for k in sorted(best)]


def _figure_legend(fig, axes) -> None:
    """One legend below the panels (unique labels of all axes), so no data are hidden."""
    seen: dict[str, Any] = {}
    for ax in np.ravel(axes):
        for h, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(list(seen.values()), list(seen), loc="lower center", ncol=min(len(seen), 4), fontsize=6.5,
               bbox_to_anchor=(0.5, 0.0))


def _smoke_mark(ax, used: list[Result]) -> None:
    if any(r.set_name == "smoke" for r in used):
        ax.text(0.5, 0.5, "SMOKE TEST\nnot a result", transform=ax.transAxes, ha="center", va="center",
                fontsize=14, color="0.6", alpha=0.35, rotation=20, zorder=0)


# --------------------------------------------------------------------------
# Uncertainty from the resolution set (GCI, Roache / Celik et al. 2008)
# --------------------------------------------------------------------------
def resolution_gci(results: list[Result]) -> dict[str, Any] | None:
    lv = {}
    for r in results:
        if r.set_name == "resolution" and "R" in r.info:
            for lab in ("coarse", "baseline", "fine"):
                if r["case"].endswith(lab):
                    lv[lab] = r
    # The baseline level is the Fig. 3 flexible case (same timing and settings, make_cases.py).
    if "baseline" not in lv:
        for r in results:
            if r.set_name == "fig3_kg182" and r["plate"] == "flexible" and "R" in r.info:
                lv["baseline"] = r
    if len(lv) < 3:
        return None
    out: dict[str, Any] = {"levels": lv}
    for q in ("R", "lag_deg"):
        f1, f2, f3 = (lv["fine"][q], lv["baseline"][q], lv["coarse"][q])
        g = vp.gci(f1, f2, f3, r=2.0, p_formal=1.0)
        out[q] = {**g, "f1": f1, "f2": f2, "f3": f3, "U_abs": g["gci_fine"] * abs(f1)}
    return out


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def fig3(results: list[Result], exp: dict, gci: dict | None, outdir: Path | None = None,
         fname: str = "heathcote_fig3_tip_history_kg182") -> Path | None:
    """Tip history at kG 1.82. With ``outdir`` (paper script) it is always saved there,
    otherwise only as a diagnostic (VARFLEXI_DIAGNOSTICS=1)."""
    import matplotlib.pyplot as plt
    cases = {p: primary(results, p, 1.82) for p in PLATES}
    if not any(cases.values()):
        print("[heathcote] Fig. 3: no kG = 1.82 case; skipped")
        return None
    fig, axes = plt.subplots(1, 2, figsize=(vp.DOUBLE_COLUMN, 0.36 * vp.DOUBLE_COLUMN), sharey=True)
    used = []
    for ax, plate in zip(axes, PLATES):
        ax.set_title(f"{PLATE_LABEL[plate]} plate, $k_G = 1.82$")
        tau = np.linspace(0.0, 2.0, 400)
        ax.plot(tau, np.cos(2 * np.pi * tau), color="k", lw=0.8, label="root (prescribed)")
        if cases[plate]:
            r = cases[plate][0]
            used.append(r)
            if gci is not None and plate == "flexible":
                a0, R, lag = r.info["tip_harmonic"]
                uR, uL = gci["R"]["U_abs"], math.radians(gci["lag_deg"]["U_abs"])
                curves = [a0 + (R + sR * uR) * np.cos(2 * np.pi * tau - (lag + sL * uL))
                          for sR in (-1, 1) for sL in (-1, 1)]
                ax.fill_between(tau, np.min(curves, 0), np.max(curves, 0), color=vp.PALETTE[0], alpha=0.2, lw=0,
                                label="numerical uncertainty (GCI)")
            ax.plot(r.trace["tau"], r.trace["tip"], color=vp.PALETTE[0], label="tip, VarFlExI")
        e = exp.get(plate, {})
        if "fig4" in e:
            ax.plot(e["fig4"][:, 0], e["fig4"][:, 1], ls="none", marker="o", mfc="none", color=vp.PALETTE[1],
                    label="tip, Heathcote et al. (2008)")
        ax.set_xlim(0, 2)
        ax.set_xlabel(r"$t/T$")
        _smoke_mark(ax, used[-1:] if cases[plate] else [])
    axes[0].set_ylabel(r"$s/a_{\mathrm{root}}$")
    _figure_legend(fig, axes)
    path = _save(fig, outdir, fname)
    plt.close(fig)
    return path


def _save(fig, outdir: Path | None, fname: str) -> Path | None:
    return vp.savefig(fig, outdir / fname) if outdir is not None else vp.save_diagnostic(fig, FIG / fname)


def _sweep_figure(results, exp, qty, exp_key, ylabel, fname, title_fmt, outdir=None):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(vp.DOUBLE_COLUMN, 0.36 * vp.DOUBLE_COLUMN))
    any_sim = False
    for ax, plate, col in zip(axes, PLATES, vp.PALETTE[:2]):
        rs = primary(results, plate)
        e = exp.get(plate, {})
        if exp_key in e:
            ax.plot(e[exp_key][:, 0], e[exp_key][:, 1], ls="none", marker="o", mfc="none", color="k",
                    label="Heathcote et al. (2008)")
        if rs:
            any_sim = True
            ax.plot([r["kG"] for r in rs], [r[qty] for r in rs], marker="s", color=col, label="VarFlExI")
        ax.set_title(title_fmt.format(PLATE_LABEL[plate]))
        ax.set_xlabel(r"$k_G$")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0.2, 2.0)
        _smoke_mark(ax, rs)
    _figure_legend(fig, axes)
    path = _save(fig, outdir, fname)
    plt.close(fig)
    if not any_sim:
        print(f"[heathcote] {fname}: no simulated points (experiment only)")
    return path


def fig4(results, exp, outdir=None, fname="heathcote_fig4_amplitude_ratio"):
    return _sweep_figure(results, exp, "R", "fig5a", r"$a_{\mathrm{tip}}/a_{\mathrm{root}}$",
                         fname, "{} plate", outdir)


def fig_phase(results, exp, outdir=None, fname="heathcote_fig5b_phase_lag"):
    return _sweep_figure(results, exp, "lag_deg", "fig5b", r"tip phase lag (deg)",
                         fname, "{} plate", outdir)


def ramp_groups(results: list[Result]) -> list[list[Result]]:
    """Cases that differ only in T_ramp (same plate, kG, dt, n_span, mesh and set)."""
    groups: dict[tuple, list[Result]] = {}
    for r in results:
        if "R" not in r.info:
            continue
        key = (r.set_name, r["plate"], round(r["kG"], 4), round(r["dt_s"], 12), r["n_span"], r["solid_mesh"])
        groups.setdefault(key, []).append(r)
    out = [sorted(g, key=lambda x: x["ramp_periods"]) for g in groups.values()
           if len({x["ramp_periods"] for x in g}) >= 2]
    out.sort(key=lambda g: SET_PRIORITY.index(g[0].set_name) if g[0].set_name in SET_PRIORITY else 99)
    return out


def fig_ramp(results, outdir=None, fname="heathcote_ramp_independence"):
    import matplotlib.pyplot as plt
    groups = ramp_groups(results)
    if not groups:
        print("[heathcote] ramp figure: no cases differing only in T_ramp; skipped")
        return None
    g = groups[0]
    fig, axes = plt.subplots(1, 2, figsize=(vp.DOUBLE_COLUMN, 0.36 * vp.DOUBLE_COLUMN))
    ax = axes[0]
    tau = np.linspace(0, 2, 400)
    ax.plot(tau, np.cos(2 * np.pi * tau), color="k", lw=0.8, label="root")
    for i, r in enumerate(g):
        ax.plot(r.trace["tau"], r.trace["tip"], color=vp.PALETTE[i % 8], ls=["-", "--", ":", "-."][i % 4],
                label=fr"$T_{{\mathrm{{ramp}}}} = {r['ramp_periods']:g}T$")
    ax.set_xlabel(r"$t/T$ (from a root top-dead-centre)")
    ax.set_ylabel(r"$s/a_{\mathrm{root}}$")
    ax.set_xlim(0, 2)
    ax.legend(fontsize=6, loc="lower left")
    ax.set_title(f"{PLATE_LABEL.get(g[0]['plate'], g[0]['plate'])}, $k_G = {g[0]['kG']:.2f}$")
    ax2 = axes[1]
    x = [r["ramp_periods"] for r in g]
    ref = min(g, key=lambda r: abs(r["ramp_periods"] - 3.0))
    dR = [100.0 * (r["R"] / ref["R"] - 1.0) for r in g]
    dL = [vp.wrap_deg(r["lag_deg"] - ref["lag_deg"]) for r in g]
    ax2.axhline(0.0, color="0.6", lw=0.5)
    ax2.plot(x, dR, marker="s", color=vp.PALETTE[0], label=r"$\Delta R / R$ (%)")
    ax2.plot(x, dL, marker="^", ls="--", color=vp.PALETTE[1], label=r"$\Delta\phi$ (deg)")
    lim = max(1.0, 1.2 * max(abs(v) for v in dR + dL))
    ax2.set_ylim(-lim, lim)
    ax2.set_xlabel(r"$T_{\mathrm{ramp}}/T$")
    ax2.set_ylabel(fr"change w.r.t. $T_{{\mathrm{{ramp}}}} = {ref['ramp_periods']:g}T$")
    ax2.set_title(fr"$R = {ref['R']:.3f}$, $\phi = {ref['lag_deg']:.1f}^\circ$ at $T_{{\mathrm{{ramp}}}} = {ref['ramp_periods']:g}T$")
    ax2.legend(fontsize=6, loc="upper right")
    for a in (ax, ax2):
        _smoke_mark(a, g)
    fig.tight_layout()
    path = _save(fig, outdir, fname)
    plt.close(fig)
    spread_R = (max(r["R"] for r in g) - min(r["R"] for r in g)) / np.mean([r["R"] for r in g])
    spread_L = max(r["lag_deg"] for r in g) - min(r["lag_deg"] for r in g)
    print(f"[heathcote] ramp independence ({g[0].set_name}): T_ramp/T = {x}; "
          f"R spread {100 * spread_R:.2f} %, lag spread {spread_L:.2f} deg")
    return path


def fig_legacy(results, exp):
    import matplotlib.pyplot as plt
    rs = [r for r in results if r.set_name == "legacy_properties" and r.trace is not None]
    if not rs:
        print("[heathcote] legacy-properties figure: no legacy_properties cases; skipped")
        return None
    fig, ax = plt.subplots(figsize=(vp.SINGLE_COLUMN, 0.75 * vp.SINGLE_COLUMN))
    tau = np.linspace(0, 2, 400)
    ax.plot(tau, np.cos(2 * np.pi * tau), color="k", lw=0.8, label="root")
    for i, r in enumerate(rs):
        ax.plot(r.trace["tau"], r.trace["tip"], color=vp.PALETTE[i + 2], label=PLATE_LABEL.get(r["plate"], r["plate"]))
    for plate, mk in (("flexible", "o"), ("inflexible", "s")):
        if "fig4" in exp.get(plate, {}):
            d = exp[plate]["fig4"]
            ax.plot(d[:, 0], d[:, 1], ls="none", marker=mk, mfc="none", color="0.3", label=f"Heathcote, {plate}")
    ax.set_xlim(0, 2)
    ax.set_xlabel(r"$t/T$")
    ax.set_ylabel(r"$s/a_{\mathrm{root}}$")
    ax.legend(fontsize=5.5, loc="lower left")
    fig.tight_layout()
    path = vp.save_diagnostic(fig, FIG / "heathcote_legacy_properties")
    plt.close(fig)
    return path


def fig_transient(results):
    import matplotlib.pyplot as plt
    rs = sorted([r for r in results if r.history is not None], key=_rank)[:8]
    if not rs:
        return None
    n = len(rs)
    ncol = 2 if n > 1 else 1
    nrow = math.ceil(n / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(vp.DOUBLE_COLUMN, 0.22 * vp.DOUBLE_COLUMN * nrow), squeeze=False)
    for ax, r in zip(axes.flat, rs):
        h = r.history
        ax.plot(h["t_over_T"], h["root"], color="k", lw=0.6, label="root")
        ax.plot(h["t_over_T"], h["tip"], color=vp.PALETTE[0], lw=0.8, label="tip")
        ax.axvspan(0, r["ramp_periods"], color="0.85", lw=0)
        ax.axvline(r["fit_start_s"] / r["period_s"], color=vp.PALETTE[1], lw=0.8, ls="--")
        ax.set_title(f"{r.set_name}/{r['case']}", fontsize=6)
        ax.set_xlabel(r"$t/T$")
        ax.set_ylabel(r"$w/a_{\mathrm{root}}$")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=6, loc="lower left")
    fig.tight_layout()
    path = vp.save_diagnostic(fig, FIG / "heathcote_transient_check")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
def validation_table(results, exp) -> pd.DataFrame:
    rows = []
    for plate in PLATES:
        e = exp.get(plate, {})
        for r in primary(results, plate):
            kg = r["kG"]
            if abs(kg - 1.82) < 1e-6 and "fig4_R" in e:
                R_exp, L_exp, src = e["fig4_R"], e["fig4_lag_deg"], "Fig. 4 (fit)"
            else:
                R_exp, L_exp, src = exp_at_kg(e, "fig5a", kg), exp_at_kg(e, "fig5b", kg), "Fig. 5 (interp.)"
            rows.append({
                "plate": plate, "kG": kg, "set": r.set_name, "R_sim": r["R"], "R_exp": R_exp,
                "R_err_pct": 100.0 * (r["R"] - R_exp) / R_exp if np.isfinite(R_exp) else float("nan"),
                "lag_sim_deg": r["lag_deg"], "lag_exp_deg": L_exp, "lag_err_deg": r["lag_deg"] - L_exp,
                "exp_source": src, "fit_periods": r["fit_periods_available"], "flag": r["flag"],
            })
    df = pd.DataFrame(rows)
    TAB.mkdir(parents=True, exist_ok=True)
    if df.empty:
        return df
    df.to_csv(TAB / "heathcote_validation_table.csv", index=False)
    tex = df.copy()
    tex["plate"] = tex["plate"].str.capitalize()
    cols = {"plate": "Plate", "kG": "$k_G$", "R_sim": "$R_{\\mathrm{sim}}$", "R_exp": "$R_{\\mathrm{exp}}$",
            "R_err_pct": "$\\Delta R$ (\\%)", "lag_sim_deg": "$\\phi_{\\mathrm{sim}}$ ($^\\circ$)",
            "lag_exp_deg": "$\\phi_{\\mathrm{exp}}$ ($^\\circ$)", "lag_err_deg": "$\\Delta\\phi$ ($^\\circ$)"}
    tex = tex[list(cols)].rename(columns=cols)
    smoke = any(df["set"] == "smoke")
    cap = ("Tip/root amplitude ratio $R=a_{\\mathrm{tip}}/a_{\\mathrm{root}}$ and tip phase lag $\\phi$ "
           "(tip peaks after root), VarFlExI vs Heathcote et al. (2008). Experimental values at $k_G=1.82$: "
           "harmonic fit of Fig. 4 with the root at top-dead-centre at $t/T=0$; elsewhere linear interpolation "
           "of the digitised Fig. 5(a,b).")
    if smoke:
        cap = "SMOKE TEST, NOT A RESULT. " + cap
    vp.latex_table(tex, TAB / "heathcote_validation_table.tex", float_format="%.3g", caption=cap,
                   label="tab:heathcote_validation")
    return df


def gci_table(gci: dict | None) -> None:
    if gci is None:
        print("[heathcote] resolution set incomplete (needs coarse, baseline, fine); no GCI table")
        return
    rows = []
    for q, lab in (("R", "$R$"), ("lag_deg", "$\\phi$ ($^\\circ$)")):
        g = gci[q]
        rows.append({"quantity": lab, "coarse": g["f3"], "baseline": g["f2"], "fine": g["f1"], "$p$": g["p"],
                     "extrapolated": g["f_ext"], "GCI$_{\\mathrm{fine}}$ (\\%)": 100 * g["gci_fine"],
                     "formal $p$ used": "yes" if g["p_used_formal"] else "no"})
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "heathcote_resolution_gci.csv", index=False)
    vp.latex_table(df, TAB / "heathcote_resolution_gci.tex", float_format="%.4g",
                   caption=("Numerical uncertainty at $k_G=1.82$ (flexible plate): $N_{\\mathrm{span}}$, plate mesh "
                            "and $\\Delta t$ refined together with $r=2$; GCI with $F_s=1.25$ (Celik et al. 2008); "
                            "the formal order 1 of the staggered coupling is used when the observed order is undefined."),
                   label="tab:heathcote_gci")


def stability_table(results_root: Path) -> pd.DataFrame:
    """Status of the fluid-stability candidates (sets `stability`, `stability_confirm`), incl. failed runs.

    A candidate passes when both repeats complete and the lift stays within +-5 N and the bound-circulation
    norm never exceeds 3x its running maximum since the end of the ramp (README, Known issue)."""
    rows = []
    for set_name in ("stability", "stability_confirm"):
        d = results_root / set_name
        if not d.is_dir():
            continue
        for case in vp.load_set(d, require_completed=False):
            f = case.cfg("solid", "root_heave_frequency_hz")
            T = 1.0 / float(f) if f else float("nan")
            t_plan = float(case.cfg("coupling", "total_time") or float("nan"))
            ch = case.coupling
            t_end = float(ch["fluid_time_s"].iloc[-1]) if ch is not None and len(ch) else 0.0
            lift_max = float(ch["lift"].abs().max()) if ch is not None and "lift" in ch else float("nan")
            jump = float("nan")
            if ch is not None and "bound_circulation_l2_norm" in ch and len(ch) > 3:
                g = ch["bound_circulation_l2_norm"].to_numpy(float)
                ramp = float(case.cfg("solid", "root_heave_ramp_periods", 0.0))
                m = ch["fluid_time_s"].to_numpy(float) >= ramp * T
                gm = np.abs(g[m])
                if gm.size > 3:
                    # |Gamma| relative to its running maximum since the end of the ramp (the norm passes
                    # near zero twice per cycle, so a step-to-step ratio is not a blow-up indicator).
                    run_max = np.maximum.accumulate(gm)
                    jump = float(np.nanmax(gm[3:] / np.maximum(run_max[:-3], 1e-12)))
            ig = case.run_dir / "results" / "fluid" / f"{case.cfg('fluid', 'run_name', 'baseline')}_inner_gamma_history.csv"
            igd = pd.read_csv(ig) if ig.exists() and ig.stat().st_size else None
            complete = case.status == "completed" and t_end >= t_plan - 1.5 * case.dt
            blown = (np.isfinite(lift_max) and lift_max > 5.0) or (np.isfinite(jump) and jump > 3.0)
            label = case.name.rsplit("_rep", 1)[0]
            rows.append({
                "set": set_name, "candidate": label, "case": case.name, "status": case.status,
                "t_end_over_T": t_end / T, "t_plan_over_T": t_plan / T, "max_abs_lift_N": lift_max,
                "max_gamma_jump_3step": jump, "relaxation": case.cfg("fluid", "relaxation"),
                "inner_sweeps": case.cfg("fluid", "inner_gamma_iterations", 0), "dt_s": case.dt,
                "inner_mean_sweeps": float(igd["sweeps"].mean()) if igd is not None else float("nan"),
                "inner_max_residual": float(igd["relative_residual"].max()) if igd is not None else float("nan"),
                "passed_run": bool(complete and not blown),
            })
    df = pd.DataFrame(rows)
    if df.empty:
        print("[heathcote] no stability / stability_confirm results; no candidate table")
        return df
    df["candidate_passed"] = df.groupby(["set", "candidate"])["passed_run"].transform(lambda v: bool(v.all()) and len(v) >= 2)
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / "heathcote_stability_candidates.csv", index=False)
    g = (df.groupby(["set", "candidate"], sort=False)
           .agg(repeats=("case", "size"), passed=("passed_run", "sum"),
                t_end=("t_end_over_T", "min"), t_plan=("t_plan_over_T", "max"),
                lift=("max_abs_lift_N", "max"), sweeps=("inner_mean_sweeps", "mean"))
           .reset_index())
    g["result"] = np.where(g["passed"] == g["repeats"], "stable", "blew up / incomplete")
    tex = g.rename(columns={"set": "set", "candidate": "candidate", "repeats": "repeats", "passed": "passed",
                            "t_end": "min $t_{\\mathrm{end}}/T$", "t_plan": "planned $t/T$",
                            "lift": "max $|L|$ (N)", "sweeps": "mean inner sweeps", "result": "result"})
    tex["candidate"] = tex["candidate"].str.replace("_", "\\_", regex=False)
    tex["set"] = tex["set"].str.replace("_", "\\_", regex=False)
    vp.latex_table(tex, TAB / "heathcote_stability_candidates.tex", float_format="%.3g",
                   caption=("Fluid-stability candidates at $k_G=1.82$ (flexible plate, 24 stations, 8x48 plate): "
                            "a run passes when it completes with $|L| < 5$ N and $\\|\\Gamma\\|_2$ "
                            "never exceeds three times its running maximum since the end of the ramp."),
                   label="tab:heathcote_stability")
    return df


def sensitivity_table(results: list[Result]) -> pd.DataFrame:
    """R and phase lag of the numerical-parameter checks at kG 1.82 relative to their reference cases:
    removal sphere (sphere_sensitivity vs fig4_kg_sweep), repeat-to-repeat (stability_confirm) and ramp."""
    by = {(r.set_name, r["case"]): r for r in results if "R" in r.info}
    rows = []

    def add(label, r, ref):
        if r is None or ref is None:
            return
        rows.append({"check": label, "case": f"{r.set_name}/{r['case']}", "reference": f"{ref.set_name}/{ref['case']}",
                     "R": r["R"], "R_ref": ref["R"], "dR_pct": 100.0 * (r["R"] / ref["R"] - 1.0),
                     "lag_deg": r["lag_deg"], "lag_ref_deg": ref["lag_deg"],
                     "dlag_deg": vp.wrap_deg(r["lag_deg"] - ref["lag_deg"])})

    ref_sw = by.get(("fig4_kg_sweep", "flexible_kG1.82")) or by.get(("fig3_kg182", "flexible_kG1.82"))
    add("wake removal sphere 1.0 m vs 2.5 m", by.get(("sphere_sensitivity", "flexible_kG1.82_sphere3.33")), ref_sw)
    add("repeat (inner iteration, r = 1)", by.get(("stability_confirm", "confirm_inner5_r1.0_rep2")),
        by.get(("stability_confirm", "confirm_inner5_r1.0_rep1")))
    for g in ramp_groups(results):
        ref = min(g, key=lambda r: abs(r["ramp_periods"] - 3.0))
        for r in g:
            if r is not ref:
                add(f"ramp {r['ramp_periods']:g}T vs {ref['ramp_periods']:g}T ({g[0].set_name})", r, ref)
    df = pd.DataFrame(rows)
    if df.empty:
        print("[heathcote] no sensitivity pairs present; no sensitivity table")
        return df
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / "heathcote_sensitivity.csv", index=False)
    tex = df[["check", "R", "R_ref", "dR_pct", "lag_deg", "lag_ref_deg", "dlag_deg"]].rename(columns={
        "check": "check", "R": "$R$", "R_ref": "$R_{\\mathrm{ref}}$", "dR_pct": "$\\Delta R$ (\\%)",
        "lag_deg": "$\\phi$ ($^\\circ$)", "lag_ref_deg": "$\\phi_{\\mathrm{ref}}$ ($^\\circ$)",
        "dlag_deg": "$\\Delta\\phi$ ($^\\circ$)"})
    cap = "Numerical-parameter sensitivity of the amplitude ratio and phase lag at $k_G=1.82$ (flexible plate)."
    if df["case"].str.startswith("smoke/").any():
        cap = "SMOKE TEST, NOT A RESULT. " + cap
    vp.latex_table(tex, TAB / "heathcote_sensitivity.tex", float_format="%.3g", caption=cap,
                   label="tab:heathcote_sensitivity")
    return df


def summary_csv(results: list[Result]) -> pd.DataFrame:
    df = pd.DataFrame([{k: v for k, v in r.info.items() if k != "tip_harmonic"} for r in results])
    if df.empty:
        return df
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / "heathcote_cases_summary.csv", index=False)
    return df


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(STUDY / "results"))
    ap.add_argument("--sets", nargs="*", default=None, help="restrict to these sets (default: all present)")
    args = ap.parse_args(argv)
    vp.set_style()
    # Remove this script's previous outputs so a figure/table that cannot be
    # produced from the present results is never left over from an older run.
    for stem in OUTPUTS:
        for ext in (".pdf", ".png", ".tex", ".csv"):
            for d in (FIG, TAB):
                (d / f"{stem}{ext}").unlink(missing_ok=True)
    warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")
    exp = load_experiment()
    for p in ("flexible", "inflexible"):
        e = exp[p]
        if "fig4_R" in e:
            print(f"[heathcote] Heathcote Fig. 4 {p}: R = {e['fig4_R']:.3f}, lag = {e['fig4_lag_deg']:+.1f} deg")
    results = collect(Path(args.results), args.sets)
    print(f"[heathcote] analysed {len(results)} case(s)")
    summary = summary_csv(results)
    if not summary.empty:
        cols = [c for c in ("set", "case", "kG", "R", "lag_deg", "root_amplitude_error_rel", "R_drift_rel",
                            "lag_drift_deg", "lift_amplitude_N", "Ct_mean", "fit_periods_available", "flag")
                if c in summary.columns]
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(summary[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    gci = resolution_gci(results)
    paths = [fig3(results, exp, gci), fig4(results, exp), fig_phase(results, exp), fig_ramp(results),
             fig_legacy(results, exp), fig_transient(results)]
    table = validation_table(results, exp)
    if not table.empty:
        print(table.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    gci_table(gci)
    stab = stability_table(Path(args.results))
    if not stab.empty:
        print(stab[["case", "status", "t_end_over_T", "max_abs_lift_N", "passed_run", "candidate_passed"]]
              .to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    sens = sensitivity_table(results)
    if not sens.empty:
        print(sens.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    if gci is not None:
        for q in ("R", "lag_deg"):
            g = gci[q]
            print(f"[heathcote] GCI {q}: fine {g['f1']:.4g}, p = {g['p']:.3g}, GCI_fine = {100 * g['gci_fine']:.2f} %")
    for p in paths:
        if p is not None:
            print(f"[heathcote] wrote {p.relative_to(STUDY)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

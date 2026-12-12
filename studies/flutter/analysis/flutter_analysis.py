#!/usr/bin/env python3
# %% [markdown]
# # Aeroelastic-instability U-sweep: analysis (revision plan P1)
#
# Per case of `results/u_sweep/`:
# * tip elastic twist (structural AoA of the tip aerodynamic station, nose up, deg) and tip
#   deflection `tip_w_displacement`;
# * a fit x(t) = x_s + A exp(-sigma t) cos(omega t + phi) over t >= T_SKIP gives the static value x_s,
#   the frequency and the damping ratio zeta = sigma / sqrt(sigma^2 + omega^2) of the dominant mode
#   (twist: 1st torsion; deflection: 1st bending);
# * a run whose response grows monotonically (or fails) beyond the onset is marked `divergent`.
#
# Divergence speed: Southwell extrapolation of the static tip twist, theta_s = a q / (1 - q/q_D)
# -> q/theta_s = 1/a - q/(a q_D), fitted over the converged sub-critical cases.  Compared with the
# linear p-k estimate (`linear_pk.py`, results/linear_pk/pk_summary.json).
#
# Outputs: tables/flutter_sweep.csv, tables/flutter_table.tex; the paper figure is written by
# studies/paper/paper_results.py (`figure()` below); figures/ here only with VARFLEXI_DIAGNOSTICS=1.

# %%
from __future__ import annotations

import json
import sys
import warnings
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

RES = STUDY / "results"
TAB = STUDY / "tables"
FIG = STUDY / "figures"
T_SKIP = 0.10   # s, impulsive start excluded from the fits


def tip_series(c):
    """(t, tip twist [deg, nose up], tip w [m], lift [N]) of one case."""
    out = {}
    if c.stations is not None and len(c.stations):
        st = c.stations
        tip = st[st.station == st.station.max()].sort_values("time_s")
        out["t_twist"] = tip.time_s.to_numpy(float)
        out["twist_deg"] = tip.structural_aoa_deg.to_numpy(float)
    if c.solid_state is not None and "tip_w_displacement" in c.solid_state:
        s = c.solid_state.sort_values("time_s")
        out["t_w"] = s.time_s.to_numpy(float)
        out["w"] = s.tip_w_displacement.to_numpy(float)
    if c.coupling is not None and "lift" in c.coupling:
        ch = c.coupling
        tcol = "time_s" if "time_s" in ch else ch.columns[0]
        out["t_lift"] = ch[tcol].to_numpy(float)
        out["lift"] = ch["lift"].to_numpy(float)
    return out


def damped_fit(t, x, f_guess):
    """x_s + A exp(-sigma t) cos(omega t + phi); returns dict or None."""
    from scipy.optimize import curve_fit
    m = np.isfinite(x) & (t >= T_SKIP)
    t, x = t[m], x[m]
    if len(t) < 20:
        return None
    t0 = t[0]
    tt = t - t0

    def model(tt, xs, A, sig, om, ph):
        return xs + A * np.exp(-sig * tt) * np.cos(om * tt + ph)
    best = None
    for fg in (f_guess, 0.7 * f_guess, 1.4 * f_guess):
        p0 = [x[-len(x) // 4:].mean(), 0.5 * np.ptp(x), 0.5, 2 * np.pi * fg, 0.0]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p, _ = curve_fit(model, tt, x, p0=p0, maxfev=20000)
        except (RuntimeError, ValueError):
            continue
        r = np.sqrt(np.mean((model(tt, *p) - x) ** 2)) / max(np.ptp(x), 1e-300)
        if best is None or r < best[1]:
            best = (p, r)
    if best is None:
        return None
    (xs, A, sig, om, ph), r = best
    om = abs(om)
    return {"static": float(xs), "f_hz": float(om / (2 * np.pi)), "zeta": float(sig / np.hypot(sig, om)),
            "sigma": float(sig), "fit_rel_rms": float(r)}


def load_pk():
    p = RES / "linear_pk" / "pk_summary.json"
    roots = RES / "linear_pk" / "pk_roots.csv"
    return (json.loads(p.read_text()) if p.exists() else None,
            pd.read_csv(roots) if roots.exists() else None)


def sweep_table(cases, pk):
    f_b = pk["f_vacuo_hz"][0] if pk else 0.4
    f_t = next((f for f, k in zip(pk["f_vacuo_hz"], pk["mode_kind"]) if k == "torsion"), 5.0) if pk else 5.0
    rows = []
    for c in cases:
        U = float(c.cfg("fluid", "vinf"))
        rho = float(c.cfg("fluid", "rho"))
        s = tip_series(c)
        rec = {"case": c.name, "status": c.status, "U_m_s": U, "q_Pa": 0.5 * rho * U ** 2,
               "t_end_s": float(s["t_twist"][-1]) if "t_twist" in s else np.nan}
        tw = damped_fit(s["t_twist"], s["twist_deg"], f_t) if "t_twist" in s else None
        bw = damped_fit(s["t_w"], s["w"], f_b) if "t_w" in s else None
        if tw:
            rec.update({f"twist_{k}": v for k, v in tw.items()})
        if bw:
            rec.update({f"w_{k}": v for k, v in bw.items()})
        if "twist_deg" in s:
            x = s["twist_deg"]
            rec["twist_final_deg"] = float(x[-1])
            rec["twist_max_abs_deg"] = float(np.nanmax(np.abs(x)))
        if "w" in s:
            rec["w_final_m"] = float(s["w"][-1])
            rec["w_max_abs_m"] = float(np.nanmax(np.abs(s["w"])))
        # divergent: failed run, the tip twist or deflection still grows (largest |value| over the
        # last third > 1.2 x that over the middle third), or the torsion fit has negative damping
        def grows(x):
            if len(x) <= 30:
                return False
            n3 = len(x) // 3
            return np.nanmax(np.abs(x[-n3:])) > 1.2 * np.nanmax(np.abs(x[-2 * n3:-n3]))
        grow = (("w" in s and grows(s["w"])) or ("twist_deg" in s and grows(s["twist_deg"]))
                or (tw is not None and tw["zeta"] < 0))
        rec["regime"] = "failed" if c.status not in ("completed", "running") else ("divergent" if grow else "converged")
        rows.append(rec)
    return pd.DataFrame(rows).sort_values("U_m_s") if rows else pd.DataFrame()


def southwell(t):
    """q_D from q/theta_s = 1/a - q/(a q_D) over the converged cases (needs >= 3)."""
    if t.empty or "twist_static" not in t:
        return None
    s = t[(t.regime == "converged") & np.isfinite(t.twist_static) & (np.abs(t.twist_static) > 1e-6)]
    if len(s) < 3:
        return None
    q, th = s.q_Pa.to_numpy(), s.twist_static.to_numpy()
    A = np.vstack([np.ones_like(q), q]).T
    (c0, c1), *_ = np.linalg.lstsq(A, q / th, rcond=None)
    if c1 >= 0:
        return None
    qD = -c0 / c1
    rho = 2 * float(s.q_Pa.iloc[0]) / float(s.U_m_s.iloc[0]) ** 2
    return {"q_D_Pa": float(qD), "U_D_m_s": float(np.sqrt(2 * qD / rho)), "n_points": int(len(s)), "intercept": float(c0),
            "slope": float(c1)}


def latex(t, sw, pk, path):
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Aeroelastic-instability U-sweep of the Table~3 plate with $E=2\times10^{7}$\,Pa "
             r"(AoA $2^\circ$, $n_\mathrm{span}=24$, $12\times48$ plate, $\Delta t=2$\,ms, 3\,s). Static tip twist $\theta_s$ and "
             r"tip deflection $w_s$, frequency and damping ratio of the first torsion mode from a damped-sinusoid fit "
             r"($t\ge0.1$\,s). Divergence speed: Southwell extrapolation of $\theta_s$ "
             + (f"($U_D={sw['U_D_m_s']:.1f}$\\,m/s from {sw['n_points']} sub-critical cases)" if sw else "(not enough sub-critical cases)")
             + (f"; linear p-k estimate (Theodorsen strip theory, plate modes) $U_D={pk['U_divergence_m_s']:.1f}$\\,m/s" if pk else "")
             + r". " + "git " + vp_git() + ".}",
             r"\label{tab:flutter}", r"\small", r"\begin{tabular}{rcccccl}", r"\toprule",
             r"$U$ [m/s] & $q$ [Pa] & $\theta_s$ [deg] & $w_s$ [mm] & $f_\theta$ [Hz] & $\zeta_\theta$ & regime \\", r"\midrule"]
    for r in t.itertuples():
        # fitted static values / damping are only meaningful for a settled (converged) response
        g = lambda k: getattr(r, k, np.nan) if r.regime == "converged" else np.nan
        lines.append(f"{r.U_m_s:.0f} & {r.q_Pa:.0f} & {g('twist_static'):.3f} & {1e3 * g('w_static'):.2f} & "
                     f"{g('twist_f_hz'):.2f} & {g('twist_zeta'):.3f} & {r.regime} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    path.write_text("\n".join(lines).replace("nan", "--"))
    return path


def vp_git():
    import subprocess
    try:
        h = subprocess.run(["git", "rev-parse", "--short=8", "HEAD"], cwd=STUDY, capture_output=True, text=True).stdout.strip()
        d = subprocess.run(["git", "status", "--porcelain"], cwd=STUDY, capture_output=True, text=True).stdout.strip()
        return h + ("+" if d else "")
    except OSError:
        return "unknown"


def figure(cases, t, sw, pk, roots, path=None):
    """Paper figure: (a) tip twist histories, (b) static twist vs U with U_D, (c) torsion damping vs U."""
    vp.set_style()
    fig, ax = plt.subplots(1, 3, figsize=(vp.DOUBLE_COLUMN, 0.34 * vp.DOUBLE_COLUMN))
    cmap = plt.get_cmap("viridis")
    Us = sorted(float(c.cfg("fluid", "vinf")) for c in cases)
    for c in sorted(cases, key=lambda c: float(c.cfg("fluid", "vinf"))):
        s = tip_series(c)
        if "t_twist" not in s:
            continue
        U = float(c.cfg("fluid", "vinf"))
        col = cmap((U - min(Us)) / max(max(Us) - min(Us), 1e-9))
        ax[0].plot(s["t_twist"], s["twist_deg"], color=col, lw=0.8, label=f"{U:.0f}")
    ax[0].set_xlabel("$t$ [s]")
    ax[0].set_ylabel(r"tip elastic twist $\theta$ [deg]")
    ax[0].legend(title="$U$ [m/s]", fontsize=5.5, title_fontsize=6, ncol=2, loc="upper left")
    if not t.empty and "twist_static" in t:
        ok = t[t.regime == "converged"]
        ax[1].plot(ok.U_m_s, ok.twist_static, "o-", color=vp.PALETTE[0], ms=3, label="rVPM, static fit")
        dv = t[t.regime != "converged"]
        if len(dv):
            ax[1].plot(dv.U_m_s, dv.get("twist_final_deg", dv.U_m_s * np.nan), "x", color=vp.PALETTE[3], ms=4,
                       label="rVPM, not converged (final value)")
        if sw:
            ax[1].axvline(sw["U_D_m_s"], color=vp.PALETTE[0], ls="--", lw=0.8, label=f"Southwell $U_D$ = {sw['U_D_m_s']:.1f}")
        if pk:
            ax[1].axvline(pk["U_divergence_m_s"], color="0.3", ls=":", lw=0.9, label=f"p-k $U_D$ = {pk['U_divergence_m_s']:.1f}")
        ax[1].set_xlabel("$U$ [m/s]")
        ax[1].set_ylabel(r"static tip twist $\theta_s$ [deg]")
        ax[1].legend(fontsize=5.5)
        if "twist_zeta" in t:
            ax[2].plot(t.U_m_s, t.twist_zeta, "o", color=vp.PALETTE[0], ms=3, label=r"rVPM, torsion $\zeta$")
    if roots is not None and pk:
        kt = [i for i, k in enumerate(pk["mode_kind"]) if k == "torsion"]
        for j, m in enumerate(kt[:1] + [0]):
            g = roots[roots["mode"] == m].sort_values("U_m_s")
            ax[2].plot(g.U_m_s, g.damping_ratio, color="0.3", ls=("-" if j == 0 else "--"), lw=0.8,
                       label=f"p-k, {pk['mode_kind'][m]} {pk['f_vacuo_hz'][m]:.2f} Hz")
    ax[2].axhline(0, color="0.6", lw=0.5)
    ax[2].set_xlabel("$U$ [m/s]")
    ax[2].set_ylabel(r"damping ratio $\zeta$")
    ax[2].legend(fontsize=5.5)
    for a, lab in zip(ax, "abc"):
        a.set_title(f"({lab})", fontsize=7, loc="left")
    fig.tight_layout()
    if path is not None:
        return vp.savefig(fig, path)
    return vp.save_diagnostic(fig, FIG / "flutter_sweep")


def main(set_name="u_sweep"):
    TAB.mkdir(parents=True, exist_ok=True)
    sd = RES / set_name
    cases = vp.load_set(sd, require_completed=False) if sd.exists() else []
    pk, roots = load_pk()
    t = sweep_table(cases, pk)
    if t.empty:
        print(f"[flutter] no cases in {sd}")
        return None
    sw = southwell(t)
    t.to_csv(TAB / "flutter_sweep.csv", index=False)
    latex(t, sw, pk, TAB / "flutter_table.tex")
    (TAB / "flutter_summary.json").write_text(json.dumps({"southwell": sw, "pk": pk and {
        k: pk[k] for k in ("U_divergence_m_s", "flutter", "first_instability", "f_vacuo_hz", "mode_kind")}}, indent=2))
    figure(cases, t, sw, pk, roots)
    print(t[["U_m_s", "regime"] + [c for c in ("twist_static", "twist_f_hz", "twist_zeta", "w_static") if c in t]].to_string(index=False))
    print(f"Southwell: {sw}")
    print(f"tables: {TAB}")
    return t


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "u_sweep")

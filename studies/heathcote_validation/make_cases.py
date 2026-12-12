#!/usr/bin/env python3
"""Generate cases.yaml of the Heathcote validation study (run once after editing the tables below).

Every case = baseline/ + the flat updates written here. Case durations follow

    t_end = (n_ramp + n_settle + n_fit) T,   T = 1/f = pi c / (kG U),

rounded up to a whole number of time steps, with

* n_ramp   : root_heave_ramp_periods of Eq. (50): 1 period for every case. The sin^2 envelope
             starts the root from rest (w = dw/dt = 0 at t = 0). The ramp length does not change
             the periodic state (December 2026 smoke tests, 1T vs 3T); a longer ramp only costs time.
* n_settle : max(1, ceil(T_SETTLE / T)) periods after the ramp that are discarded.
             T_SETTLE = 2.5 s is about five e-folding times of the slowest wet bending
             mode (flexible preset: f_wet ~ 2.8 Hz, circulatory damping ratio ~0.12,
             tau = 1/(zeta omega) ~ 0.5 s) and 7.5 convective times c/U, so the start-up
             wake has left the plate; the analysis checks this (first- vs second-half
             harmonic fit of the window);
* n_fit    : periods kept after settling: 2 for the k_G = 1.82 cases (paper Fig. 3 / Heathcote
             Fig. 4 shows t/T = 0-2), 1 for the k_G sweep (one amplitude ratio and phase per k_G).
             The analysis fits these periods and checks stationarity by comparing the last whole
             period with the one before it (R and phase change).

The analysis takes the fit window from the notes written here (fit_start_periods),
i.e. strictly after the ramp plus the settling time (audit F23).
"""

from __future__ import annotations

import math
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
U, C, A_OVER_C, DT = 0.30, 0.10, 0.175, 5.0e-3
T_SETTLE = 2.5

# Plate presets of review/changes_validation.md sec. 6.6 (APPROXIMATE: Heathcote et al.
# 2008 Table 1 was not available). Equivalent homogeneous plates; thickness_ratio = h / c.
_E_STEEL = 2.0e11
_EI_RODS = 2.0 * _E_STEEL * math.pi * 0.008 ** 4 / 64.0          # two 8 mm steel rods
_H_INFLEX = (12.0 * (1.0 - 0.3 ** 2) * _EI_RODS / (_E_STEEL * C)) ** (1.0 / 3.0)
# Calibration (analysis/calibrate_plates.py): one-mode base-excitation fit of the wet first
# frequency to Heathcote Fig. 5(a) amplitude + Fig. 5(b) phase, E scaled by (f_fit / f_preset)^2.
#   flexible:   f_wet 2.71 +- 0.08 Hz vs 2.74 Hz with 200 GPa -> E 1.95e11: the 1 mm steel sheet value is
#               kept (Chimakurthi et al., AIAA 2009, model this wing as 1 mm steel, E = 210 GPa).
#   inflexible: f_wet 5.36 +- 0.13 Hz vs 17.6 Hz for two clamped rods -> E_eq 1.85e10 at h 3.53 mm
#               (EI 7.4 N m^2; the rods-only plate is ~11x too stiff: mount/rod compliance).
_E_INFLEX_CAL = 1.85e10
PLATES = {
    "flexible": {"thickness_ratio": 1.0e-3 / C, "E": _E_STEEL, "nu": 0.3, "rho_s": 10.9 / 1.0e-3},
    "inflexible": {"thickness_ratio": _H_INFLEX / C, "E": _E_INFLEX_CAL, "nu": 0.3, "rho_s": 16.0 / _H_INFLEX},
    "inflexible_rods": {"thickness_ratio": _H_INFLEX / C, "E": _E_STEEL, "nu": 0.3, "rho_s": 16.0 / _H_INFLEX},
    # Paper Table 5 values (tuned in vacuo, h = 1 mm, rho = 1100, nu = 0.35), run with the
    # corrected physics (added mass, Vkin) to document why physical properties are needed.
    "legacy_E2.6e10": {"thickness_ratio": 0.01, "E": 2.6e10, "nu": 0.35, "rho_s": 1100.0},
    "legacy_E3.4e9": {"thickness_ratio": 0.01, "E": 3.4e9, "nu": 0.35, "rho_s": 1100.0},
}
KG_SWEEP = [0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.82, 1.9]


def frequency(kg: float) -> float:
    return kg * U / (math.pi * C)


def case(name, plate, kg, *, n_ramp=1.0, n_settle=None, n_fit=1, dt=DT, fluid=None, solid=None,
         coupling=None, role=""):
    f = frequency(kg)
    T = 1.0 / f
    if n_settle is None:
        n_settle = max(1, math.ceil(T_SETTLE / T))
    periods = n_ramp + n_settle + n_fit
    n_steps = math.ceil(periods * T / dt - 1e-9)
    s = {**PLATES[plate], "root_heave_amplitude": round(A_OVER_C * C, 12), "root_heave_frequency_hz": f,
         "root_heave_ramp_periods": float(n_ramp), **(solid or {})}
    s = {k: (float(v) if isinstance(v, float) else v) for k, v in s.items()}
    out = {
        "name": name,
        "fluid": dict(fluid or {}),
        "solid": s,
        "coupling": {"total_time": round(n_steps * dt, 10), "n_steps": n_steps, **(coupling or {})},
        "notes": {"plate": plate, "kG": kg, "frequency_hz": f, "period_s": T, "ramp_periods": float(n_ramp),
                  "settle_periods": float(n_settle), "fit_periods": float(n_fit),
                  "fit_start_periods": float(n_ramp + n_settle), "dt": dt, "role": role},
    }
    if not out["fluid"]:
        del out["fluid"]
    return out


def kg_tag(kg: float) -> str:
    return f"kG{kg:.2f}"


def build() -> dict:
    sets = {}
    smoke_mesh = {"nx": 4, "ny": 20}
    smoke_kw = dict(dt=0.01, fluid={"n_span": 10}, n_settle=0.5, n_fit=1, role="smoke")
    sets["smoke"] = {
        "description": "pipeline check only (dt 0.01, 10 stations, 4x20 plate, 2-2.5 T): NOT a result",
        "cases": [
            case("smoke_flexible_kG1.82", "flexible", 1.82, n_ramp=0.5, solid=smoke_mesh,
                 coupling={"comm_nspan": 10}, **smoke_kw),
            case("smoke_inflexible_kG1.82", "inflexible", 1.82, n_ramp=0.5, solid=smoke_mesh,
                 coupling={"comm_nspan": 10}, **smoke_kw),
            case("smoke_flexible_kG1.30", "flexible", 1.30, n_ramp=0.5, solid=smoke_mesh,
                 coupling={"comm_nspan": 10}, **smoke_kw),
        ],
    }
    sets["fig3_kg182"] = {
        "description": "paper Fig. 3: tip history at kG 1.82, both plates (1T ramp + 5T settle + 2T shown/fitted)",
        "cases": [case(f"{p}_kG1.82", p, 1.82, n_fit=2, role="fig3") for p in ("flexible", "inflexible")],
    }
    # kG 1.82 is not repeated here: the analysis takes it from fig3_kg182 (SET_PRIORITY), so the paper
    # validation is 2 (Fig. 3) + 2 x 9 (sweep) = 20 cases.
    sets["fig4_kg_sweep"] = {
        "description": "paper Fig. 4 + phase lag vs Heathcote Fig. 5(a)/(b): kG 0.3-1.9 step 0.2 (kG 1.82 from fig3_kg182), both plates; 1T ramp + max(1, ceil(2.5 s/T)) T settle + 1T fitted",
        "cases": [case(f"{p}_{kg_tag(kg)}", p, kg, role="sweep") for p in ("flexible", "inflexible")
                  for kg in KG_SWEEP if kg != 1.82],
    }
    # Numerical uncertainty (error bar of R and phase at kG 1.82, flexible): the wing stations (n_span)
    # and the plate mesh are refined together by r = 2 at the paper time step. The baseline level is
    # fig3_kg182/flexible_kG1.82 itself (same timing: 1T ramp + 5T settle + 2T fit), so only coarse and
    # fine are run here. The time step is not refined: a smaller step makes the fluid instability of
    # README "Known issue" worse.
    res = [("coarse", 20, 5, 60), ("fine", 80, 20, 240)]
    sets["resolution"] = {
        "description": "numerical uncertainty at kG 1.82 (flexible): n_span and plate mesh refined together, r = 2; "
                       "baseline level = fig3_kg182/flexible_kG1.82",
        "cases": [case(f"flexible_kG1.82_{lab}", "flexible", 1.82, n_fit=2, fluid={"n_span": ns},
                       solid={"nx": nx, "ny": ny}, coupling={"comm_nspan": ns}, role=f"resolution_{lab}")
                  for lab, ns, nx, ny in res],
    }
    return {
        "study": "heathcote_validation",
        "baseline": "./baseline",
        "default_sets": ["fig3_kg182"],
        "sets": sets,
    }


HEADER = """# Heathcote et al. (2008) heaving-plate validation through the production solver (run.sh).
# GENERATED by make_cases.py (edit that file, then: python make_cases.py).
# Each case = baseline/ + these flat updates; notes are copied to run_manifest.yaml and
# give the analysis the plate, kG and the harmonic-fit window (fit_start_periods).
"""

if __name__ == "__main__":
    spec = build()
    text = yaml.safe_dump(spec, sort_keys=False, width=120, default_flow_style=None)
    (HERE / "cases.yaml").write_text(HEADER + text, encoding="utf-8")
    n = sum(len(s["cases"]) for s in spec["sets"].values())
    steps = {k: sum(c["coupling"]["n_steps"] for c in s["cases"]) for k, s in spec["sets"].items()}
    print(f"wrote cases.yaml: {n} cases; steps per set: {steps}")

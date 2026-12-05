#!/usr/bin/env python3
"""Generate cases.yaml of the Heathcote validation study (run once after editing the tables below).

Every case = baseline/ + the flat updates written here. Case durations follow

    t_end = (n_ramp + n_settle + n_fit) T,   T = 1/f = pi c / (kG U),

rounded up to a whole number of time steps, with

* n_ramp   : root_heave_ramp_periods of Eq. (50) (paper: 3);
* n_settle : max(1, ceil(T_SETTLE / T)) periods after the ramp that are discarded.
             T_SETTLE = 2.5 s is about five e-folding times of the slowest wet bending
             mode (flexible preset: f_wet ~ 2.8 Hz, circulatory damping ratio ~0.12,
             tau = 1/(zeta omega) ~ 0.5 s) and 7.5 convective times c/U, so the start-up
             wake has left the plate; the analysis checks this (first- vs second-half
             harmonic fit of the window);
* n_fit    : periods used for the harmonic fit (paper Fig. 3 shows 2 of them).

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
PLATES = {
    "flexible": {"thickness_ratio": 1.0e-3 / C, "E": _E_STEEL, "nu": 0.3, "rho_s": 10.9 / 1.0e-3},
    "inflexible": {"thickness_ratio": _H_INFLEX / C, "E": _E_STEEL, "nu": 0.3, "rho_s": 16.0 / _H_INFLEX},
    # Paper Table 5 values (tuned in vacuo, h = 1 mm, rho = 1100, nu = 0.35), run with the
    # corrected physics (added mass, Vkin) to document why physical properties are needed.
    "legacy_E2.6e10": {"thickness_ratio": 0.01, "E": 2.6e10, "nu": 0.35, "rho_s": 1100.0},
    "legacy_E3.4e9": {"thickness_ratio": 0.01, "E": 3.4e9, "nu": 0.35, "rho_s": 1100.0},
}
KG_SWEEP = [0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.82, 1.9]
# Reduced Fig. 4 (revision plan P0b): run these first with --only (about a third of the cost).
KG_REDUCED = [0.5, 0.9, 1.3, 1.82]
# Inner fixed-point Gamma iteration (fluid/src/inner_gamma.jl), no Gamma under-relaxation.
INNER_GAMMA = {"relaxation": 1.0, "inner_gamma_iterations": 5}


def frequency(kg: float) -> float:
    return kg * U / (math.pi * C)


def case(name, plate, kg, *, n_ramp=3.0, n_settle=None, n_fit=4, dt=DT, fluid=None, solid=None,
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
            case("smoke_flexible_kG1.82_ramp1T", "flexible", 1.82, n_ramp=1.0, solid=smoke_mesh,
                 coupling={"comm_nspan": 10}, **{**smoke_kw, "role": "smoke_ramp"}),
        ],
    }
    sets["fig3_kg182"] = {
        "description": "paper Fig. 3: tip history at kG 1.82, both plates (3T ramp + 5T settle + 6T fit)",
        "cases": [case(f"{p}_kG1.82", p, 1.82, n_fit=6, role="fig3") for p in ("flexible", "inflexible")],
    }
    sets["fig4_kg_sweep"] = {
        "description": "paper Fig. 4 + phase lag vs Heathcote Fig. 5(b): kG 0.3-1.9 (step 0.2) and 1.82, both plates",
        "cases": [case(f"{p}_{kg_tag(kg)}", p, kg, role="sweep") for p in ("flexible", "inflexible") for kg in KG_SWEEP],
    }
    sets["ramp"] = {
        "description": "ramp independence of the steady amplitude/phase: T_ramp = 1T, 3T, 5T at kG 1.82 (flexible)",
        "cases": [case(f"flexible_kG1.82_ramp{n}T", "flexible", 1.82, n_ramp=float(n), n_settle=5, role="ramp")
                  for n in (1, 3, 5)],
    }
    res = [("coarse", 20, 5, 60, 0.01), ("baseline", 40, 10, 120, 0.005), ("fine", 80, 20, 240, 0.0025)]
    sets["resolution"] = {
        "description": "numerical uncertainty at kG 1.82 (flexible): n_span, plate mesh and dt refined together, r = 2",
        "cases": [case(f"flexible_kG1.82_{lab}", "flexible", 1.82, n_settle=5, dt=dt, fluid={"n_span": ns},
                       solid={"nx": nx, "ny": ny}, coupling={"comm_nspan": ns}, role=f"resolution_{lab}")
                  for lab, ns, nx, ny, dt in res],
    }
    sets["legacy_properties"] = {
        "description": "paper Table 5 plates (E 2.6e10 / 3.4e9, h 1 mm, rho 1100) with the corrected physics",
        "cases": [case(f"{p}_kG1.82", p, 1.82, n_settle=5, role="legacy") for p in ("legacy_E2.6e10", "legacy_E3.4e9")],
    }
    # Fluid-stability reproducer (README "Known issue"): flexible, kG 1.82, 1T ramp,
    # 4T long (the instability appears at t/T = 1.8-2.2 with this ramp), coarse
    # 24 stations / 8x48 plate as in the diagnosis runs, two repeats per candidate
    # because the FMM is not bitwise deterministic.
    stab_mesh = {"nx": 8, "ny": 48}
    candidates = [
        ("control_r0.7", {}, DT),
        ("sigma_surface_0.05", {"sigma_surface": 0.05}, DT),
        ("sigma_max2_every1", {"sigma_max_factor": 2.0, "remove_every": 1}, DT),
        ("r0.5_sigma_max5_every1", {"relaxation": 0.5, "sigma_max_factor": 5.0, "remove_every": 1}, DT),
        ("r0.5_sigma_max2_every1", {"relaxation": 0.5, "sigma_max_factor": 2.0, "remove_every": 1}, DT),
        ("r0.3", {"relaxation": 0.3}, DT),
        ("dt0.0025", {}, 0.0025),
        ("dt0.01", {}, 0.01),
        # Revision plan P0, step 2: inner fixed-point Gamma iteration (Aitken), no Gamma filter.
        ("inner5_r1.0", INNER_GAMMA, DT),
        ("inner5_r1.0_dt0.0025", INNER_GAMMA, 0.0025),
    ]
    sets["stability"] = {
        "description": "fluid-stability candidates (1T-ramp reproducer, kG 1.82 flexible, 4T, 2 repeats); see README",
        "cases": [case(f"stab_{lab}_rep{rep}", "flexible", 1.82, n_ramp=1.0, n_settle=1, n_fit=2, dt=dt,
                       fluid={"n_span": 24, **fl}, solid=stab_mesh, coupling={"comm_nspan": 24},
                       role=f"stability_{lab}")
                  for lab, fl, dt in candidates for rep in (1, 2)],
    }
    # Confirmation of the inner-iteration candidate with the paper ramp: 3T ramp + 1T + 2T = 6T, twice.
    sets["stability_confirm"] = {
        "description": "P0 confirmation: inner Gamma iteration (5 sweeps, Aitken, relaxation 1) with the 3T ramp, 6T, 2 repeats",
        "cases": [case(f"confirm_inner5_r1.0_rep{rep}", "flexible", 1.82, n_ramp=3.0, n_settle=1, n_fit=2,
                       fluid={"n_span": 24, **INNER_GAMMA}, solid=stab_mesh, coupling={"comm_nspan": 24},
                       role="stability_confirm_inner5_r1.0")
                  for rep in (1, 2)],
    }
    # Wake truncation: removal sphere 1.0 m (3.33 span = 10 c) instead of 2.5 m. Compare with
    # fig4_kg_sweep/flexible_kG1.82 (same timing); justifies the reduced Fig. 4 sweep.
    sets["sphere_sensitivity"] = {
        "description": "removal-sphere sensitivity: flexible kG 1.82 with sphere_factor 3.33 (1.0 m); compare with fig4_kg_sweep/flexible_kG1.82",
        "cases": [case("flexible_kG1.82_sphere3.33", "flexible", 1.82, fluid={"sphere_factor": 3.333333333333333},
                       role="sphere_sensitivity")],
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

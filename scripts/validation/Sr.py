"""Gust Strouhal-number sweep.

The production fluid has one time-periodic input: the cyclic freestream gust
V = V0 + G (x - x_ref) + A * sin(2 pi f t + phase + k.x)  (fluid/src/freestream.jl),
configured by ``freestream_frequency_hz`` (f) and ``freestream_oscillation`` (A).
This sweep sets f from a chord-based Strouhal number

    St_c = f * c_ref / vinf,    c_ref = (root_chord + tip_chord) / 2,

(reduced frequency k = pi * St_c).  It refuses to run when the baseline gust
amplitude is zero, because f then has no effect and every case would be the
baseline steady run.

Usage: python scripts/validation/Sr.py [--dry-run] [--overwrite] [--results-root DIR]
"""

from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from run_case import baseline_configs, run_case, sweep_cli

STROUHAL_VALUES = [0.05, 0.1, 0.2]   # chord-based; edit to the range of interest


if __name__ == "__main__":
    sweep_cli(__doc__)
    base = baseline_configs()
    amplitude = [float(a) for a in base["fluid"].get("freestream_oscillation", [0, 0, 0])]
    if not any(abs(a) > 0.0 for a in amplitude):
        sys.exit(
            "Sr sweep refused: the baseline gust amplitude freestream_oscillation = "
            f"{amplitude} is zero, so freestream_frequency_hz has no effect and all Strouhal cases "
            "would be identical. Set a non-zero freestream_oscillation in the baseline fluid config first."
        )
    vinf = float(base["fluid"]["vinf"])
    root_chord = float(base["solid"]["root_chord"])
    c_ref = 0.5 * (root_chord + float(base["solid"].get("tip_chord", root_chord)))
    for st in STROUHAL_VALUES:
        frequency = st * vinf / c_ref
        run_case(
            case_name=f"St_{st:g}",
            fluid_updates={"freestream_frequency_hz": frequency},
            notes={"St_c": st, "definition": "St_c = f * c_ref / vinf", "vinf": vinf, "c_ref": c_ref,
                   "gust_amplitude_m_s": amplitude},
        )

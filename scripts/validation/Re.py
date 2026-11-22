"""Chord Reynolds-number sweep, realised through the fluid kinematic viscosity.

No solver reads a key called ``Re`` (AUDIT F16).  The fluid reads ``nu``
(fluid_params.yaml), so each case sets

    nu = vinf * c_ref / Re,   c_ref = (root_chord + tip_chord) / 2  (solid_params.yaml)

at the baseline freestream speed.  nu only reaches the physics through the
VPM CoreSpreading viscous scheme (setup.jl); with viscous_scheme = none it is
used for nothing but an unused ``mu``.  The sweep therefore refuses to run
when the fluid is inviscid and has no section polar, because every case would
be the same simulation under a different label.

Usage: python scripts/validation/Re.py [--dry-run] [--overwrite] [--results-root DIR]
"""

from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from run_case import baseline_configs, run_case, sweep_cli

RE_VALUES = [10000, 20000, 30000]
INVISCID = ("none", "nothing", "false", "off", "")


def check_viscous_model(fluid: dict) -> None:
    scheme = str(fluid.get("viscous_scheme", "")).strip().lower()
    polar = str(fluid.get("section_polar", "") or "").strip()
    if scheme in INVISCID and not polar:
        sys.exit(
            "Re sweep refused: the baseline fluid is inviscid (viscous_scheme = "
            f"{fluid.get('viscous_scheme')!r}) and has no section polar (section_polar = {polar!r}). "
            "The kinematic viscosity nu then has no effect on the solution, so all Re cases would be "
            "identical. Enable viscous_scheme: CoreSpreading (or a Re-dependent section polar) in the "
            "baseline config first."
        )
    if scheme in INVISCID:
        print(
            "warning: viscous_scheme is none; nu only matters if the section polar "
            f"{polar!r} is Re-dependent. A fixed polar table makes all Re cases identical.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    sweep_cli(__doc__)
    base = baseline_configs()
    check_viscous_model(base["fluid"])
    vinf = float(base["fluid"]["vinf"])
    root_chord = float(base["solid"]["root_chord"])
    c_ref = 0.5 * (root_chord + float(base["solid"].get("tip_chord", root_chord)))
    for re_c in RE_VALUES:
        nu = vinf * c_ref / re_c
        run_case(
            case_name=f"Re_{re_c}",
            fluid_updates={"nu": nu},
            notes={"Re_c": re_c, "definition": "Re_c = vinf * c_ref / nu", "vinf": vinf, "c_ref": c_ref},
        )

"""Start-up ramp sweep: nothing to sweep in the production solver.

There is no configuration key for a physical start-up ramp:

* the production fluid starts impulsively (no heave/plunge kinematics and no
  freestream ramp key in fluid_params.yaml);
* the Heathcote validation drivers hard-code the ramp (Tramp = 3/f) in
  fluid/fluid_validation_span_heave_viscous.jl and
  solid/elastodynamics_reisner_span_for_validation.py (AUDIT F19), so a sweep
  would first need a validation config key read by both drivers;
* solid ``force_ramp_iters`` is the number of fixed-load Newton continuation
  stages inside one time step, a solver setting that must not change a
  converged solution, not a time ramp.

This script therefore exits with an explanation instead of launching
identical runs.
"""

import sys

if __name__ == "__main__":
    sys.exit(
        "ramp sweep: nothing is sweepable. The production solver has no start-up ramp key; the "
        "validation drivers hard-code Tramp = 3/f; solid force_ramp_iters is a Newton load-continuation "
        "count, not a physical ramp. Add a ramp key read by the solver before defining this sweep."
    )

## An Aeroelastic Solver Integrating Reformulated-Vortex-Particle and Finite-Element Methods across Non-Conforming Interfaces
### $\texttt{VarFlExI}$: Variable Fidelity Unsteady Flow – FEniCS Exchange Interface

This codebase implements **$\texttt{VarFlExI}$**, a partitioned framework that couples the reformulated vortex particle method of $\texttt{FLOWUnsteady}$ (actuator-surface lifting surface + rVPM wake) with a geometrically nonlinear Reissner–Mindlin plate in $\texttt{FEniCS}$ (generalized-α in time) for two-way, explicitly staggered $\textit{FSI}$ simulations on non-conforming interfaces.

**Interface transfer.** Loads go from the fluid force-application points (bound vortex, 1/4 chord) to the plate through common-refinement (CRM), moment-constrained CRM (MC-CRM, optionally with a mixed-moment constraint) or a true Wendland-C2 RBF interpolant. The geometry the fluid uses is rebuilt from leading- and trailing-edge displacements by *separate* 1-D operators, not by the transpose of the load map. Interface work is therefore not conserved by construction; `studies/work_conservation/THEORY.md` proves when it is conserved anyway (exactly for rigid motions if the load map conserves force and moment and the geometry map reproduces rigid motions; to second order for smooth deformations), and every coupled run writes the actual per-step balance (fluid force × motion of its application points vs. work done on the structure) to `coupling/interface_energy_history.csv`.

<img width="1084" height="565" alt="VarFlExI fluid solver" src="https://github.com/user-attachments/assets/c95eef81-2e2f-4ae7-a6c4-f92f189bae21" />
<img width="1018" height="416" alt="VarFlExI structural solver" src="https://github.com/user-attachments/assets/be8b5697-d437-4b4d-97ae-6784b91a0f01" />

### Layout

| path | content |
|---|---|
| `run.sh` | launches one coupled case: coupler (`coupling/varflexi.py`), solid (`solid/structural_solver.py`), fluid (`fluid/fluid.jl`). Configs come from `$VARFLEXI_CONFIG_DIR` (default `config/`). |
| `config/` | example configuration (flat YAML; the fluid parser rejects nested keys) |
| `fluid/` | FLOWUnsteady driver (`fluid.jl`, `src/`) |
| `solid/` | FEniCS Reissner–Mindlin solver (`structural_solver.py`, `utils/`, vendored `fenics_shells/`) |
| `coupling/` | socket coupler and transfer operators (`utils/`) |
| `verification/mms_2/` | method of manufactured solutions (code) |
| `studies/` | everything that produces the paper's results: one folder per study with `cases.yaml`, `run.sh`, analysis and figures. Start with `studies/README.md` and `studies/COMMANDS.md`. |
| `review/` | audit (`AUDIT_FINDINGS.md`) and the record of every correction (`CORRECTIONS_REPORT.md`) |

### Requirements

* **Python** 3.10 with FEniCS 2019.1 (legacy `dolfin`; conda env `fenics-env`), numpy, scipy, pandas, matplotlib, PyYAML, h5py; `pip install -r requirements.txt` inside the FEniCS environment covers the pure-Python part.
* **Julia** 1.10 with the FLOWUnsteady project one directory above this repository (`--project=..`, `Project.toml`/`Manifest.toml` there), including FLOWUnsteady, FLOWVLM, FLOWVPM and JSON.
* If Julia fails to load OpenSSL inside the conda environment, `studies/common/env.sh` puts Julia's own `libcrypto` first on `LD_LIBRARY_PATH` (set `VARFLEXI_JULIA_SSL_LIB` if your artifact path differs).

### Running

```bash
# one case with the example configuration
bash run.sh
# a paper study (see studies/COMMANDS.md for the full ordered list)
cd studies/mms && ./run.sh all
```

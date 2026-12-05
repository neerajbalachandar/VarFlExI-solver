"""Shared post-processing for the VarFlExI studies (figures for the CMAME paper).

* ``set_style``      : Elsevier/CMAME figure style (vector PDF, Type-42 fonts,
                       single column 90 mm / double column 190 mm).
* ``load_case``      : read every output of one coupled case written by run.sh.
* ``observed_order``, ``richardson``, ``gci``: verification arithmetic
                       (Roache 1998; Celik et al. 2008, J. Fluids Eng. 130).
* ``harmonic_fit``   : least-squares a0 + a cos(wt) + b sin(wt) fit.

The readers use the column names written by the current code
(coupling/varflexi.py CSV_COLUMNS, solid/structural_solver.py, fluid/src/execute.jl).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import yaml

MM = 1.0 / 25.4
SINGLE_COLUMN = 90 * MM
DOUBLE_COLUMN = 190 * MM

# Okabe-Ito: colour-blind safe and distinguishable in greyscale with markers.
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#F0E442"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]


def set_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.5,
        "axes.linewidth": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "legend.frameon": False,
        "axes.prop_cycle": mpl.cycler(color=PALETTE),
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 150,
    })


def savefig(fig, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=300)
    return path.with_suffix(".pdf")


def diagnostics_enabled() -> bool:
    """True when VARFLEXI_DIAGNOSTICS=1: the study analyses then also save their
    diagnostic (non-paper) figures. The paper figures are written only by
    studies/paper/paper_results.py."""
    return os.environ.get("VARFLEXI_DIAGNOSTICS", "0").strip().lower() in ("1", "true", "yes", "on")


def save_diagnostic(fig, path: Path | str) -> Path | None:
    """Save a diagnostic figure only if diagnostics_enabled(); otherwise drop it (returns None)."""
    if not diagnostics_enabled():
        return None
    return savefig(fig, path)


# --------------------------------------------------------------------------
# Case readers
# --------------------------------------------------------------------------
@dataclass
class Case:
    run_dir: Path
    manifest: dict[str, Any]
    configs: dict[str, dict[str, Any]]
    coupling: pd.DataFrame | None = None
    energy: pd.DataFrame | None = None
    solid: pd.DataFrame | None = None
    solid_state: pd.DataFrame | None = None
    fluid_diag: pd.DataFrame | None = None
    stations: pd.DataFrame | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.manifest.get("case_name", self.run_dir.name)

    @property
    def status(self) -> str:
        return self.manifest.get("status", "unknown")

    def cfg(self, group: str, key: str, default: Any = None) -> Any:
        return self.configs.get(group, {}).get(key, default)

    @property
    def dt(self) -> float:
        return float(self.cfg("coupling", "total_time")) / int(self.cfg("coupling", "n_steps"))

    @property
    def c_ref(self) -> float:
        return 0.5 * (float(self.cfg("solid", "root_chord")) + float(self.cfg("solid", "tip_chord", self.cfg("solid", "root_chord"))))

    @property
    def vinf(self) -> float:
        return float(self.cfg("fluid", "vinf"))


def _read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return None


def load_case(run_dir: Path | str) -> Case:
    """Read one case directory produced by studies/common/run_study.py."""
    run_dir = Path(run_dir)
    manifest = yaml.safe_load((run_dir / "run_manifest.yaml").read_text()) if (run_dir / "run_manifest.yaml").exists() else {}
    configs = {}
    for group, fname in (("fluid", "fluid_params.yaml"), ("solid", "solid_params.yaml"), ("coupling", "coupling_params.yaml")):
        p = run_dir / "config" / fname
        configs[group] = yaml.safe_load(p.read_text()) if p.exists() else {}
    res = run_dir / "results"
    case = Case(run_dir=run_dir, manifest=manifest or {}, configs=configs)
    case.coupling = _read_csv(res / "coupling" / "coupling_history.csv")
    case.energy = _read_csv(res / "coupling" / "interface_energy_history.csv")
    solid_dir = res / "solid"
    diag_name = configs["solid"].get("diag_csv_filename", "solid_v18_diagnostics.csv")
    case.solid = _read_csv(solid_dir / diag_name)
    case.solid_state = _read_csv(solid_dir / "solid_state_history.csv")
    run_name = configs["fluid"].get("run_name", "baseline")
    fluid_dir = res / "fluid"
    case.fluid_diag = _read_csv(fluid_dir / f"{run_name}_coupling_diagnostics.csv")
    case.stations = _read_csv(fluid_dir / f"{run_name}_aerodynamic_station_history.csv")
    meta = res / "coupling" / "coupling_run_metadata.json"
    if meta.exists():
        try:
            case.metadata = json.loads(meta.read_text())
        except json.JSONDecodeError:
            pass
    return case


def load_set(set_dir: Path | str, require_completed: bool = True) -> list[Case]:
    """All cases of one set, in the order of their manifests' creation."""
    set_dir = Path(set_dir)
    cases = [load_case(d) for d in sorted(set_dir.iterdir()) if (d / "run_manifest.yaml").exists()]
    if require_completed:
        skipped = [c.name for c in cases if c.status != "completed"]
        if skipped:
            print(f"[varflexi_post] {set_dir.name}: skipping cases not completed: {skipped}")
        cases = [c for c in cases if c.status == "completed"]
    return cases


def mean_spanwise(stations: pd.DataFrame, column: str, t_start: float) -> pd.DataFrame:
    """Time average of a station quantity over t >= t_start, per station."""
    s = stations[stations["time_s"] >= t_start]
    out = s.groupby("station").agg(y=("y_cp_m", "mean"), value=(column, "mean")).reset_index()
    return out.sort_values("y")


# --------------------------------------------------------------------------
# Verification arithmetic
# --------------------------------------------------------------------------
def observed_order(h: Sequence[float], e: Sequence[float]) -> np.ndarray:
    """Pairwise observed orders p_k = ln(e_k/e_{k+1}) / ln(h_k/h_{k+1})."""
    h = np.asarray(h, float)
    e = np.asarray(e, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:])


def three_level_order(f1: float, f2: float, f3: float, r: float) -> float:
    """Observed order from three solutions (f1 finest) at a constant ratio r."""
    num = (f3 - f2)
    den = (f2 - f1)
    if den == 0 or num / den <= 0:
        return float("nan")
    return math.log(num / den) / math.log(r)


def richardson(f1: float, f2: float, r: float, p: float) -> float:
    return f1 + (f1 - f2) / (r ** p - 1.0)


def gci(f1: float, f2: float, f3: float, r: float, fs: float = 1.25, p_formal: float | None = None) -> dict[str, float]:
    """Grid convergence index of the finest solution (Roache; Celik et al. 2008).

    Returns the observed order p, the Richardson estimate, GCI_fine (relative),
    and the asymptotic-range ratio GCI_23 / (r^p GCI_12) (close to 1 when in range).
    If the observed order is undefined (oscillatory convergence) p_formal is used
    and flagged with p_used_formal = 1.
    """
    p = three_level_order(f1, f2, f3, r)
    used_formal = 0.0
    if not np.isfinite(p):
        if p_formal is None:
            return {"p": float("nan"), "f_ext": float("nan"), "gci_fine": float("nan"), "asymptotic_ratio": float("nan"), "p_used_formal": 0.0}
        p, used_formal = p_formal, 1.0
    e12 = abs((f2 - f1) / f1) if f1 != 0 else float("nan")
    e23 = abs((f3 - f2) / f2) if f2 != 0 else float("nan")
    gci12 = fs * e12 / (r ** p - 1.0)
    gci23 = fs * e23 / (r ** p - 1.0)
    return {
        "p": p,
        "f_ext": richardson(f1, f2, r, p),
        "gci_fine": gci12,
        "asymptotic_ratio": gci23 / (r ** p * gci12) if gci12 else float("nan"),
        "p_used_formal": used_formal,
    }


def harmonic_fit(t: Iterable[float], y: Iterable[float], omega: float) -> dict[str, float]:
    """Least squares y ~ a0 + a cos(wt) + b sin(wt); returns amplitude and phase of cos(wt - phi)."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    A = np.column_stack([np.ones_like(t), np.cos(omega * t), np.sin(omega * t)])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    a0, a, b = coef
    resid = y - A @ coef
    return {
        "mean": float(a0),
        "amplitude": float(math.hypot(a, b)),
        "phase_rad": float(math.atan2(b, a)),   # y ~ a0 + R cos(wt - phase)
        "rms_residual": float(np.sqrt(np.mean(resid ** 2))),
    }


def wrap_deg(x: float) -> float:
    return (x + 180.0) % 360.0 - 180.0


def latex_table(df: pd.DataFrame, path: Path | str, float_format: str = "%.3e", caption: str = "", label: str = "") -> Path:
    """booktabs LaTeX table for direct inclusion in the manuscript."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = df.to_latex(index=False, float_format=lambda v: float_format % v if np.isfinite(v) else "--", escape=False)
    body = body.replace("\\toprule", "\\toprule").replace("\\midrule", "\\midrule")
    text = body
    if caption or label:
        text = "\\begin{table}[t]\n\\centering\n" + (f"\\caption{{{caption}}}\n" if caption else "") + (f"\\label{{{label}}}\n" if label else "") + body + "\\end{table}\n"
    path.write_text(text)
    return path

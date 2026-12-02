#!/usr/bin/env python3
"""Near-wake vorticity on a FIXED control volume at FIXED resolution (replaces
notebooks/analysis.ipynb; audit F33).

The old notebook evaluated the particle field on a 32^3 grid that tracked the
cumulative particle bounding box, so the box grew from 0.27 m to 23.7 m and the
spacing from 0.008 m to 0.74 m (dx/sigma = 308): its enstrophy / RMS-vorticity
histories measured grid dilution, not the wake.  Here every snapshot of every
case is evaluated on one box (in chords, attached to the undeformed wing) with
one spacing h <= sigma_vpm of the finest case, so histories and cases are
comparable.  Integrals use trapezoidal weights (audit F71).

Steps
1. ``fluid/postprocess_particle_fields.jl`` (FLOWUnsteady ``computefluiddomain``; shed wake
   particles only unless --include-static)
   evaluates U and the particle vorticity W on the box for the saved snapshots
   ``<run_name>_pfield.N.h5`` (written every ``nsteps_save`` steps).
2. This script reads the XMF/HDF5 grids and writes
   ``tables/<set>_wake_<case>.csv``  (t*, enstrophy, max|W|, midspan Gamma_y in the box)
   ``figures/<set>/wake_<case>.pdf`` (midspan x-z slices of W_y c/U at three times,
   one colour scale, and the fixed-box enstrophy history).

Usage (from the study folder, after a case has run):

    python analysis/wake_field.py --set smoke --case smoke_timing_table3
    python analysis/wake_field.py --set conv_dt --case dt_0.001 --h 0.015 --skip-julia

The Julia step loads FLOWUnsteady (about 1-2 min) and costs one FMM evaluation
per snapshot; the grid has (L_x/h)(L_y/h)(L_z/h) nodes (about 7e4 for the
default box and h = 0.015 m).
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

STUDY_DIR = Path(__file__).resolve().parents[1]
REPO = STUDY_DIR.parents[1]
sys.path.insert(0, str(STUDY_DIR.parent / "common"))
os.environ.setdefault("MPLCONFIGDIR", str(Path(os.environ.get("TMPDIR", "/tmp")) / "matplotlib"))

import matplotlib  # noqa: E402

if "ipykernel" not in sys.modules:
    matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
import matplotlib.pyplot as plt  # noqa: E402

import varflexi_post as vp  # noqa: E402
from run_case import sanitize_name  # noqa: E402

# Fixed near-wake box in chords (x from the root leading edge, y spanwise,
# z vertical).  At alpha = 8 deg the wake leaves the trailing edge along the
# freestream (slope tan 8 deg = 0.14), so z is offset upward.
BOX_CHORDS = {"x": (-0.5, 6.0), "y_over_b": (-0.1, 1.1), "z": (-1.0, 1.5)}


def box_bounds(c: float, b: float) -> list[float]:
    return [BOX_CHORDS["x"][0] * c, BOX_CHORDS["x"][1] * c,
            BOX_CHORDS["y_over_b"][0] * b, BOX_CHORDS["y_over_b"][1] * b,
            BOX_CHORDS["z"][0] * c, BOX_CHORDS["z"][1] * c]


def run_julia(fluid_dir: Path, out_dir: Path, steps: list[int], bounds: list[float], h: float,
              config_dir: Path, include_static: bool = False) -> None:
    n = [max(2, int(round((bounds[2 * i + 1] - bounds[2 * i]) / h))) for i in range(3)]
    cmd = ["julia", f"--project={REPO.parent}", str(REPO / "fluid" / "postprocess_particle_fields.jl"),
           "--input", str(fluid_dir), "--output", str(out_dir),
           "--steps", ",".join(map(str, steps)),
           "--bounds", ",".join(f"{v:.6g}" for v in bounds),
           "--nx", str(n[0]), "--ny", str(n[1]), "--nz", str(n[2]),
           "--fluid-config", str(config_dir / "fluid_params.yaml"),
           "--solid-config", str(config_dir / "solid_params.yaml"),
           "--coupling-config", str(config_dir / "coupling_params.yaml"),
           "--include-static", "true" if include_static else "false"]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True, cwd=REPO)


def read_grid(xmf: Path) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    import h5py

    root = ET.parse(xmf).getroot()
    tnode = next((e for e in root.iter() if e.tag.endswith("Time")), None)
    time = float(tnode.attrib["Value"]) if tnode is not None else float("nan")
    geom = next(e for e in root.iter() if e.tag.endswith("Geometry"))
    gitem = next(e for e in geom.iter() if e.tag.endswith("DataItem"))
    h5name, gds = gitem.text.strip().split(":", 1)
    attrs = {}
    for a in (e for e in root.iter() if e.tag.endswith("Attribute")):
        di = next((e for e in a.iter() if e.tag.endswith("DataItem")), None)
        if di is not None and di.text and ":" in di.text:
            attrs[a.attrib.get("Name", "")] = di.text.strip().split(":", 1)[1]
    with h5py.File(xmf.parent / h5name, "r") as hf:
        xyz = np.asarray(hf[gds], float)
        if xyz.shape[0] == 3 and xyz.shape[1] != 3:
            xyz = xyz.T
        axes = [np.unique(np.round(xyz[:, i], 10)) for i in range(3)]
        nx, ny, nz = (len(a) for a in axes)
        if nx * ny * nz != len(xyz):
            raise ValueError(f"{xmf}: not a structured grid")
        order = np.lexsort((xyz[:, 0], xyz[:, 1], xyz[:, 2]))
        fields = {}
        for name, ds in attrs.items():
            if ds in hf:
                arr = np.asarray(hf[ds])
                if arr.ndim == 2 and arr.shape[0] == 3 and arr.shape[1] != 3:
                    arr = arr.T
                fields[name] = arr[order].reshape((nz, ny, nx) + arr.shape[1:])
    return time, axes[0], axes[1], axes[2], fields


def trap_weights(x: np.ndarray) -> np.ndarray:
    w = np.zeros_like(x)
    d = np.diff(x)
    w[:-1] += 0.5 * d
    w[1:] += 0.5 * d
    return w


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--h", type=float, default=None, help="grid spacing [m] (default: sigma_vpm of the case, capped at 0.015 m)")
    ap.add_argument("--steps", default=None, help="snapshot steps, e.g. 0,10,20 (default: all saved)")
    ap.add_argument("--skip-julia", action="store_true", help="reuse an existing reconstruction")
    ap.add_argument("--include-static", action="store_true",
                    help="also evaluate the static (surface/bound) particles; by default only the shed wake "
                         "is evaluated, because the bound-vortex cores dominate the integrals and the last "
                         "snapshot has no static file")
    ap.add_argument("--results-root", default=str(STUDY_DIR / "results"))
    args = ap.parse_args(argv)

    run_dir = Path(args.results_root) / sanitize_name(args.set) / sanitize_name(args.case)
    case = vp.load_case(run_dir)
    c, b, U = case.c_ref, float(case.cfg("solid", "span")), case.vinf
    run_name = case.cfg("fluid", "run_name", "baseline")
    fluid_dir = run_dir / "results" / "fluid"
    sigma = float(case.manifest.get("derived", {}).get("sigma_vpm_m", 0.015))
    h = args.h or min(sigma, 0.015)
    out_dir = run_dir / "results" / "wake_field_fixed"
    available = sorted(int(m.group(1)) for p in fluid_dir.glob(f"{run_name}_pfield.*.h5")
                       if (m := re.search(r"\.(\d+)\.h5$", p.name)))
    if not available:
        print(f"No particle snapshots in {fluid_dir}")
        return 1
    steps = [int(s) for s in args.steps.split(",")] if args.steps else available
    bounds = box_bounds(c, b)
    if not args.skip_julia:
        out_dir.mkdir(parents=True, exist_ok=True)
        run_julia(fluid_dir, out_dir, steps, bounds, h, run_dir / "config", args.include_static)

    files = sorted(out_dir.glob("*_fluiddomain.*.xmf"), key=lambda p: int(re.search(r"\.(\d+)\.xmf$", p.name).group(1)))
    files = [f for f in files if int(re.search(r"\.(\d+)\.xmf$", f.name).group(1)) in steps]
    if not files:
        print(f"No reconstructed grids in {out_dir}")
        return 1
    rows, frames = [], []
    for f in files:
        t, x, y, z, F = read_grid(f)
        W = np.asarray(F["W"], float)                     # (nz, ny, nx, 3)
        if not np.isfinite(W).any():                    # no shed particles yet (step 0)
            W = np.zeros_like(W)
        W = np.nan_to_num(W)
        wz, wy, wx = trap_weights(z), trap_weights(y), trap_weights(x)
        vol = wz[:, None, None] * wy[None, :, None] * wx[None, None, :]
        w2 = np.sum(W ** 2, axis=-1)
        iy = int(np.argmin(np.abs(y - 0.5 * b)))
        # spanwise vorticity flux through the midspan x-z plane of the box (= circulation
        # of the bound + shed spanwise vorticity contained in the box)
        gamma_y = float(np.sum(W[:, iy, :, 1] * wz[:, None] * wx[None, :]))
        step = int(re.search(r"\.(\d+)\.xmf$", f.name).group(1))
        rows.append({"step": step, "time_s": t, "tstar": t * U / c, "h_m": float(np.mean(np.diff(x))),
                     "enstrophy_m3_s2": float(np.sum(w2 * vol)), "max_abs_W_s": float(np.sqrt(w2.max())),
                     "gamma_y_midspan_m2_s": gamma_y})
        frames.append((t, x, z, W[:, iy, :, 1]))
    df = pd.DataFrame(rows)
    tables = STUDY_DIR / "tables"
    tables.mkdir(exist_ok=True)
    df.to_csv(tables / f"{args.set}_wake_{sanitize_name(args.case)}.csv", index=False)
    print(df.to_string(index=False))

    vp.set_style()
    pick = sorted(set(np.linspace(0, len(frames) - 1, min(3, len(frames))).round().astype(int)))
    vmax = max(np.percentile(np.abs(frames[i][3]), 99.5) for i in pick) * c / U or 1.0
    fig, axes = plt.subplots(1, len(pick) + 1, figsize=(vp.DOUBLE_COLUMN, 0.27 * vp.DOUBLE_COLUMN),
                             gridspec_kw={"width_ratios": [1] * len(pick) + [0.9]})
    im = None
    for ax, i in zip(axes, pick):
        t, x, z, wy = frames[i]
        im = ax.pcolormesh(x / c, z / c, wy * c / U, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto",
                           rasterized=True)
        ax.plot([0, 1], [0, 0], "k-", lw=1.2)
        ax.set_aspect("equal")
        ax.set_title(fr"$t^*={t * U / c:.1f}$")
        ax.set_xlabel(r"$x/c_\mathrm{ref}$")
    axes[0].set_ylabel(r"$z/c_\mathrm{ref}$")
    if im is not None:
        fig.colorbar(im, ax=list(axes[:len(pick)]), label=r"$\omega_y c_\mathrm{ref}/U_\infty$ ($y=b/2$)",
                     shrink=0.8, pad=0.01)
    ax = axes[-1]
    ax.plot(df.tstar, df.enstrophy_m3_s2 / (U ** 2 * b), "o-", ms=2.5, color=vp.PALETTE[0])
    ax.set_xlabel(r"$tU_\infty/c_\mathrm{ref}$")
    ax.set_ylabel(r"$\int_V|\omega|^2\,dV/(U_\infty^2 b)$")
    ax.set_title(f"fixed box, $h={df.h_m.iloc[0]:.3g}$ m")
    p = vp.savefig(fig, STUDY_DIR / "figures" / args.set / f"wake_{sanitize_name(args.case)}")
    plt.close(fig)
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

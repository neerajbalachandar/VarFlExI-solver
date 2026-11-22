#!/usr/bin/env python3
"""Reproducible time-complexity benchmark sweeps for VarFlExI.

Each benchmark run gets its own directory with its own configs
(``<run_dir>/config``, written in the flat format the fluid parser reads) and
is launched with ``VARFLEXI_CONFIG_DIR`` pointing there; ``config/`` is never
modified.  A background thread samples process-tree memory while run.sh runs.

Timing model (all from ``coupling/coupling_history.csv``, post-warm-up rows):

* ``step_wall``      = ``coupler_step_wall_time``: wall time of one coupler
  loop iteration.  The fluid and solid run serially, so
  step_wall = fluid_advance + fluid_callback + solid_step + other.
* disjoint phases:   ``fluid_advance`` (``fluid_advance_between_callbacks_time``,
  the rVPM/FMM advance), ``fluid_callback`` (``fluid_step_time``),
  ``solid_step`` (``solid_step_time``) and ``other`` = step_wall - their sum
  (socket exchange, coupler processing, logging).  ``frac_*`` uses only these,
  so the fractions sum to one.
* solid sub-timers (solve, F->S, S->F, I/O) are reported as fractions of
  ``solid_step``, never of the step wall time.

Old result files (no ``coupler_step_wall_time``/``fluid_time_s``) are still
read, with a warning: the step wall time then falls back to the sum of the
coupler's scheduling stages, and the solid-message timers are shifted back by
one row (they used to arrive one row late).

Sweeps: ``dt``; ``fluid_span`` (VLM n_span, solid fixed, comm_nspan = n_span);
``solid_mesh`` ((nx, ny), fluid fixed); ``pperstep``.  The fluid_span and
solid_mesh sweeps replace the old "spatial" sweep, which changed only the fluid
(ny was max(n, 80) = 80 for every case).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_case import (  # noqa: E402
    normalize_case_updates,
    prepare_case,
    prepare_run_dir,
    write_manifest,
)

CONFIG_DIR = REPO_ROOT / "config"
THREAD_ENV_KEYS = [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "JULIA_NUM_THREADS",
]
# Disjoint wall-clock phases of one coupled step.
COMPONENT_COLUMNS = {
    "fluid_advance": "fluid_advance_between_callbacks_time",
    "fluid_callback": "fluid_step_time",
    "solid_step": "solid_step_time",
    "step_wall": "coupler_step_wall_time",
}
PHASES = ("fluid_advance", "fluid_callback", "solid_step")
# Sub-timers inside solid_step (reported as fractions of solid_step).
SOLID_COMPONENT_COLUMNS = {
    "solid_solve": "solid_solve_time",
    "f_to_s": "force_transfer_apply_time",
    "s_to_f": "geometry_transfer_apply_time",
    "solid_io": "solid_io_time",
}
# Legacy fallback for step_wall: the coupler loop is exactly these stages
# (plus CSV/JSONL bookkeeping), so their sum is the step wall time.
LEGACY_STEP_WALL_STAGES = (
    "wait_for_solid_geometry_time",
    "server_send_geometry_time",
    "wait_for_fluid_force_time",
    "server_force_processing_time",
    "server_send_force_time",
    "wait_for_solid_diagnostic_time",
)
# In legacy files these arrived with the *next* step's geometry message.
LEGACY_SHIFTED_COLUMNS = (
    "solid_step_time",
    "solid_solve_time",
    "geometry_transfer_apply_time",
    "solid_io_time",
)
SETUP_METADATA_KEYS = {
    "setup_crm_force_s": "crm_force_operator_setup_time_s",
    "setup_rbf_force_s": "rbf_force_operator_setup_time_s",
    "setup_rbf_geometry_s": "rbf_geometry_operator_setup_time_s",
    "setup_crm_geometry_s": "crm_geometry_operator_setup_time_s",
}


@dataclass(frozen=True)
class BenchCase:
    sweep: str
    parameter: str
    value: Any
    name: str
    fluid_updates: dict[str, Any] = field(default_factory=dict)
    solid_updates: dict[str, Any] = field(default_factory=dict)
    coupling_updates: dict[str, Any] = field(default_factory=dict)


def sanitize(value: Any) -> str:
    out = str(value).strip().replace(" ", "_")
    for ch in "/\\:=,":
        out = out.replace(ch, "_")
    return out


# --------------------------------------------------------------------------
# Memory sampling (background thread; AUDIT F53)
# --------------------------------------------------------------------------
def proc_children_map() -> dict[int, list[int]]:
    children: dict[int, list[int]] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
            # comm may contain spaces; fields after the closing parenthesis are fixed.
            rest = stat[stat.rindex(")") + 2:].split()
            pid = int(entry.name)
            ppid = int(rest[1])
        except Exception:
            continue
        children.setdefault(ppid, []).append(pid)
    return children


def descendants(root_pid: int) -> set[int]:
    children = proc_children_map()
    todo = [root_pid]
    seen: set[int] = set()
    while todo:
        pid = todo.pop()
        if pid in seen:
            continue
        seen.add(pid)
        todo.extend(children.get(pid, []))
    return seen


def memory_bytes_for_pid(pid: int) -> tuple[int, int | None]:
    """(RSS, PSS) in bytes.  PSS splits shared pages between processes."""
    rss = 0
    try:
        fields = Path(f"/proc/{pid}/statm").read_text().split()
        rss = int(fields[1]) * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        pass
    pss = None
    try:
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            if line.startswith("Pss:"):
                pss = int(line.split()[1]) * 1024
                break
    except Exception:
        pss = None
    return rss, pss


def process_tree_memory(root_pid: int) -> tuple[int, int | None, int]:
    pids = descendants(root_pid)
    rss_total, pss_total, pss_ok = 0, 0, True
    for pid in pids:
        rss, pss = memory_bytes_for_pid(pid)
        rss_total += rss
        if pss is None:
            pss_ok = False
        else:
            pss_total += pss
    return rss_total, (pss_total if pss_ok else None), len(pids)


def read_last_step(coupling_csv: Path) -> int:
    """Step of the last complete CSV row, reading only the file tail."""
    try:
        with coupling_csv.open("rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 65536))
            lines = f.read().decode("utf-8", errors="replace").splitlines()
    except OSError:
        return -1
    for line in reversed(lines):
        head = line.split(",", 1)[0].strip()
        try:
            return int(float(head))
        except ValueError:
            continue
    return -1


class MemorySampler(threading.Thread):
    """Sample the process tree every ``interval`` s, independent of solver output."""

    def __init__(self, root_pid: int, interval: float, sample_csv: Path, coupling_csv: Path, start: float):
        super().__init__(daemon=True)
        self.root_pid = root_pid
        self.interval = interval
        self.sample_csv = sample_csv
        self.coupling_csv = coupling_csv
        self.start_time = start
        self.stop_event = threading.Event()
        self.peak: dict[str, Any] = {"bytes": 0, "metric": "pss", "elapsed_s": 0.0, "step": -1, "phase": "simulation"}
        self.error: str | None = None

    def run(self) -> None:
        try:
            with self.sample_csv.open("w", newline="", encoding="utf-8") as sf:
                writer = csv.DictWriter(
                    sf, fieldnames=["elapsed_s", "rss_bytes", "rss_mib", "pss_bytes", "pss_mib", "n_processes", "step", "phase"]
                )
                writer.writeheader()
                while True:
                    self.sample(writer)
                    sf.flush()
                    if self.stop_event.wait(self.interval):
                        break
        except Exception as exc:  # never kill the benchmark because of the sampler
            self.error = f"{type(exc).__name__}: {exc}"

    def sample(self, writer: csv.DictWriter) -> None:
        rss, pss, nproc = process_tree_memory(self.root_pid)
        elapsed = time.perf_counter() - self.start_time
        step = read_last_step(self.coupling_csv)
        phase = "setup" if step < 1 else "simulation"
        writer.writerow({
            "elapsed_s": f"{elapsed:.9e}",
            "rss_bytes": rss,
            "rss_mib": f"{rss / 1048576.0:.9e}",
            "pss_bytes": "" if pss is None else pss,
            "pss_mib": "" if pss is None else f"{pss / 1048576.0:.9e}",
            "n_processes": nproc,
            "step": step,
            "phase": phase,
        })
        value, metric = (pss, "pss") if pss is not None else (rss, "rss")
        if value > int(self.peak["bytes"]):
            self.peak = {"bytes": value, "metric": metric, "elapsed_s": elapsed, "step": step, "phase": phase}


def fixed_env(threads: int, run_config_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    for key in THREAD_ENV_KEYS:
        env[key] = str(threads)
    env["PYTHONPATH"] = f"{REPO_ROOT}:{env.get('PYTHONPATH', '')}"
    env["VARFLEXI_BENCHMARK"] = "1"
    env["VARFLEXI_CONFIG_DIR"] = str(run_config_dir)
    return env


def run_monitored(command: list[str], cwd: Path, log_path: Path, sample_csv: Path,
                  coupling_csv: Path, threads: int, cpu_list: str | None,
                  sample_interval: float, run_config_dir: Path) -> tuple[float, dict[str, Any]]:
    env = fixed_env(threads, run_config_dir)
    launch = list(command)
    if cpu_list:
        launch = ["taskset", "-c", cpu_list, *launch]

    start = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(launch, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        sampler = MemorySampler(proc.pid, sample_interval, sample_csv, coupling_csv, start)
        sampler.start()
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                print(line, end="")
                log.write(line)
            rc = proc.wait()
        finally:
            sampler.stop_event.set()
            sampler.join(timeout=10.0)
    wall = time.perf_counter() - start
    if sampler.error:
        warnings.warn(f"memory sampler failed: {sampler.error}")
    if rc != 0:
        raise subprocess.CalledProcessError(rc, launch)
    return wall, sampler.peak


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------
def numeric(value: Any, default: float = math.nan) -> float:
    try:
        return float(value)
    except Exception:
        return default


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing benchmark input: {path}")
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def column_values(header: list[str], rows: list[dict[str, str]], column: str, *, shift: int = 0) -> list[float]:
    """Per-row values of ``column``; raises KeyError if the column is not in the CSV header.

    ``shift = 1`` takes row k+1's value for row k (legacy solid-message timers).
    """
    if column not in header:
        raise KeyError(f"column '{column}' not in coupling_history.csv header")
    values = [numeric(row.get(column)) for row in rows]
    if shift:
        values = values[shift:] + [math.nan] * shift
    return values


def sum_column(header: list[str], rows: list[dict[str, str]], column: str, keep: list[bool], *, shift: int = 0) -> float:
    """Sum ``column`` over the kept rows.  Missing columns raise instead of summing to 0."""
    values = column_values(header, rows, column, shift=shift)
    return math.fsum(v for v, k in zip(values, keep) if k)


def load_metadata(run_results: Path) -> dict[str, Any]:
    path = run_results / "coupling" / "coupling_run_metadata.json"
    if not path.exists():
        warnings.warn(f"{path} is missing: setup times and n_structural_dof are unavailable")
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def problem_size(configs: dict[str, dict[str, Any]], header: list[str], rows: list[dict[str, str]],
                 metadata: dict[str, Any]) -> dict[str, Any]:
    fluid, solid, coupling = configs["fluid"], configs["solid"], configs["coupling"]
    n_span = int(fluid["n_span"])
    n_chord = int(fluid.get("n_chord", 1))
    nx, ny = int(solid["nx"]), int(solid["ny"])
    n_dof = metadata.get("n_structural_dof")
    if n_dof is not None:
        n_dof_source = "solid V.dim() (coupling_run_metadata.json)"
        n_dof = int(n_dof)
    else:
        n_dof = 5 * (2 * nx + 1) * (2 * ny + 1)
        n_dof_source = "formula 5(2nx+1)(2ny+1) (n_structural_dof missing from metadata)"
        warnings.warn(f"n_structural_dof not in coupling_run_metadata.json; using {n_dof_source}")
    if "particle_count" in header:
        counts = [v for v in column_values(header, rows, "particle_count") if math.isfinite(v)]
    else:
        warnings.warn("particle_count column missing from coupling_history.csv")
        counts = []
    return {
        "dt": float(coupling["total_time"]) / int(coupling["n_steps"]),
        "n_steps": int(coupling["n_steps"]),
        "n_surface": n_span * n_chord,
        "n_structural_dof": n_dof,
        "n_structural_dof_source": n_dof_source,
        "n_span": n_span,
        "n_chord": n_chord,
        "nx": nx,
        "ny": ny,
        "n_pperstep": int(fluid["particles_per_step"]),
        "n_particles": counts[-1] if counts else math.nan,
        "n_particles_max": max(counts) if counts else math.nan,
    }


def aggregate_run(run_dir: Path, configs: dict[str, dict[str, Any]], warm: int, wall_s: float, peak: dict[str, Any],
                  sweep: str, parameter: str, value: Any, run_id: int, threads: int, cpu_list: str | None) -> dict[str, Any]:
    run_results = run_dir / "results"
    header, rows = read_csv(run_results / "coupling" / "coupling_history.csv")
    if not rows:
        raise RuntimeError(f"{run_dir}: coupling_history.csv has no rows")
    metadata = load_metadata(run_results)

    legacy_order = "fluid_time_s" not in header
    if legacy_order:
        warnings.warn(
            f"{run_dir}: legacy coupling_history.csv (no fluid_time_s); solid-message timers are shifted "
            "back one row to their own step"
        )

    def shift_for(column: str) -> int:
        return 1 if legacy_order and column in LEGACY_SHIFTED_COLUMNS else 0

    steps = [int(numeric(r.get("step"), -1)) for r in rows]
    phase_values = {
        name: column_values(header, rows, COMPONENT_COLUMNS[name], shift=shift_for(COMPONENT_COLUMNS[name]))
        for name in PHASES
    }
    if COMPONENT_COLUMNS["step_wall"] in header:
        step_wall = column_values(header, rows, COMPONENT_COLUMNS["step_wall"])
        step_wall_source = COMPONENT_COLUMNS["step_wall"]
    else:
        warnings.warn(
            f"{run_dir}: '{COMPONENT_COLUMNS['step_wall']}' missing (old coupler); using the sum of the "
            "coupler scheduling stages as the step wall time"
        )
        stage_values = [column_values(header, rows, c) for c in LEGACY_STEP_WALL_STAGES]
        step_wall = [math.fsum(v) for v in zip(*stage_values)]
        step_wall_source = "sum(" + ", ".join(LEGACY_STEP_WALL_STAGES) + ")"

    # Benchmark rows: after warm-up, and with every phase finite.
    keep = []
    n_dropped = 0
    for i, step in enumerate(steps):
        if step <= warm:
            keep.append(False)
            continue
        ok = math.isfinite(step_wall[i]) and all(math.isfinite(phase_values[p][i]) for p in PHASES)
        keep.append(ok)
        n_dropped += 0 if ok else 1
    if n_dropped:
        warnings.warn(f"{run_dir}: dropped {n_dropped} post-warm-up row(s) with missing phase timings")
    n_bench = sum(keep)

    totals = {name: math.fsum(v for v, k in zip(phase_values[name], keep) if k) for name in PHASES}
    t_wall = math.fsum(v for v, k in zip(step_wall, keep) if k)
    totals["other"] = t_wall - math.fsum(totals[p] for p in PHASES)
    if t_wall > 0 and totals["other"] < -1.0e-3 * t_wall:
        warnings.warn(
            f"{run_dir}: phases sum to more than the step wall time ({-totals['other']:.3f} s over); "
            "the timers are not disjoint"
        )

    solid_sub = {}
    for name, column in SOLID_COMPONENT_COLUMNS.items():
        try:
            solid_sub[name] = sum_column(header, rows, column, keep, shift=shift_for(column))
        except KeyError:
            warnings.warn(f"{run_dir}: solid sub-timer column '{column}' missing")
            solid_sub[name] = math.nan

    setup = {out_key: numeric(metadata.get(meta_key)) for out_key, meta_key in SETUP_METADATA_KEYS.items()}
    size = problem_size(configs, header, rows, metadata)
    out = {
        "sweep": sweep,
        "parameter": parameter,
        "parameter_value": value,
        "run_id": run_id,
        "run_dir": str(run_dir),
        "n_warm": warm,
        "n_benchmark_steps": n_bench,
        "n_dropped_rows": n_dropped,
        "legacy_schema": legacy_order,
        "step_wall_source": step_wall_source,
        "wall_total_s": wall_s,
        "t_benchmark_s": t_wall,
        "mean_step_s": t_wall / n_bench if n_bench else math.nan,
        **setup,
        "m_peak_bytes": peak["bytes"],
        "m_peak_mib": peak["bytes"] / 1048576.0,
        "m_peak_metric": peak.get("metric", "rss"),
        "t_peak_s": peak["elapsed_s"],
        "n_step_peak": peak["step"],
        "phase_peak": peak["phase"],
        "threads": threads,
        "cpu_list": cpu_list or "",
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    out.update(size)
    for name in (*PHASES, "other"):
        out[f"t_{name}_s"] = totals[name]
        out[f"mean_{name}_step_s"] = totals[name] / n_bench if n_bench else math.nan
        out[f"frac_{name}"] = totals[name] / t_wall if t_wall > 0 else math.nan
    for name, total in solid_sub.items():
        out[f"t_{name}_s"] = total
        out[f"mean_{name}_step_s"] = total / n_bench if n_bench else math.nan
        out[f"solidfrac_{name}"] = total / totals["solid_step"] if totals["solid_step"] > 0 else math.nan
    return out


# --------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------
def parse_mesh(text: str) -> tuple[int, int]:
    nx, ny = text.lower().split("x")
    return int(nx), int(ny)


def make_cases(total_time: float, dt_values: list[float], fluid_span_values: list[int],
               solid_mesh_values: list[tuple[int, int]], p_values: list[int], sweeps: set[str]) -> list[BenchCase]:
    cases: list[BenchCase] = []
    if "dt" in sweeps:
        for dt in dt_values:
            n_steps = int(round(total_time / dt))
            cases.append(BenchCase("dt", "dt", dt, f"dt_{sanitize(dt)}",
                                   coupling_updates={"total_time": total_time, "n_steps": n_steps}))
    if "fluid_span" in sweeps:
        for n in fluid_span_values:
            cases.append(BenchCase("fluid_span", "n_span", n, f"n_span_{n}",
                                   fluid_updates={"n_span": n}, coupling_updates={"comm_nspan": n}))
    if "solid_mesh" in sweeps:
        for nx, ny in solid_mesh_values:
            cases.append(BenchCase("solid_mesh", "nx_ny", f"{nx}x{ny}", f"nx_{nx}_ny_{ny}",
                                   solid_updates={"nx": nx, "ny": ny}))
    if "pperstep" in sweeps:
        for pper in p_values:
            cases.append(BenchCase("pperstep", "particles_per_step", pper, f"pperstep_{pper}",
                                   fluid_updates={"particles_per_step": pper}))
    return cases


def stats(values: list[float]) -> tuple[float, float, float]:
    vals = [v for v in values if math.isfinite(v)]
    if not vals:
        return math.nan, math.nan, math.nan
    mean = statistics.mean(vals)
    var = statistics.variance(vals) if len(vals) > 1 else 0.0
    return mean, var, math.sqrt(var)


def write_aggregate(raw_rows: list[dict[str, Any]], path: Path) -> None:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in raw_rows:
        groups.setdefault((row["sweep"], row["parameter"], str(row["parameter_value"])), []).append(row)
    metric_cols = [
        c
        for c in raw_rows[0]
        if c.startswith(("t_", "mean_", "setup_", "frac_", "solidfrac_"))
        or c in ("m_peak_mib", "m_peak_bytes", "wall_total_s")
    ]
    size_cols = ["n_structural_dof", "n_span", "n_surface", "nx", "ny", "dt", "n_steps", "n_pperstep", "n_particles"]
    fieldnames = ["sweep", "parameter", "parameter_value", "n_runs", "run_dirs", *size_cols]
    for col in metric_cols:
        fieldnames.extend([f"{col}_mean", f"{col}_variance", f"{col}_std"])
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for key, rows in sorted(groups.items()):
            out = {"sweep": key[0], "parameter": key[1], "parameter_value": key[2], "n_runs": len(rows),
                   "run_dirs": json.dumps([r["run_dir"] for r in rows])}
            for col in size_cols:
                out[col] = rows[0].get(col)
            for col in metric_cols:
                mean, var, std = stats([numeric(r.get(col)) for r in rows])
                out[f"{col}_mean"] = mean
                out[f"{col}_variance"] = var
                out[f"{col}_std"] = std
            w.writerow(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VarFlExI time-complexity benchmarks")
    parser.add_argument("--results-root", default=str(REPO_ROOT / "results" / "time_complexity"))
    parser.add_argument("--config-dir", default=str(CONFIG_DIR), help="baseline config directory (read only)")
    parser.add_argument("--sweeps", default="dt,fluid_span,solid_mesh,pperstep",
                        help="comma-separated subset of dt, fluid_span, solid_mesh, pperstep")
    parser.add_argument("--total-time", type=float, default=0.20)
    parser.add_argument("--dt-values", default="0.004,0.002,0.001")
    parser.add_argument("--fluid-span-values", default="20,40,80", help="VLM n_span levels (solid fixed)")
    parser.add_argument("--solid-mesh-values", default="8x40,15x80,30x160", help="solid nx x ny levels (fluid fixed)")
    parser.add_argument("--pperstep-values", default="1,2,4")
    parser.add_argument("--n-runs", type=int, default=3)
    parser.add_argument("--n-warm", type=int, default=10)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--cpu-list", default=None)
    parser.add_argument("--sample-interval", type=float, default=0.25)
    parser.add_argument("--dry-run", action="store_true", help="write per-run configs + manifests only")
    parser.add_argument("--overwrite", action="store_true", help="delete existing run directories instead of refusing")
    args = parser.parse_args()

    sweeps = {s.strip() for s in args.sweeps.split(",") if s.strip()}
    unknown = sweeps - {"dt", "fluid_span", "solid_mesh", "pperstep"}
    if unknown:
        parser.error(f"unknown sweep(s): {sorted(unknown)}")

    results_root = Path(args.results_root).expanduser().resolve()
    config_dir = Path(args.config_dir).expanduser().resolve()
    raw_csv = results_root / "benchmark_runs.csv"
    agg_csv = results_root / "benchmark_summary.csv"
    results_root.mkdir(parents=True, exist_ok=True)

    cases = make_cases(
        args.total_time,
        [float(v) for v in args.dt_values.split(",") if v.strip()],
        [int(v) for v in args.fluid_span_values.split(",") if v.strip()],
        [parse_mesh(v) for v in args.solid_mesh_values.split(",") if v.strip()],
        [int(v) for v in args.pperstep_values.split(",") if v.strip()],
        sweeps,
    )
    raw_rows: list[dict[str, Any]] = []
    for case in cases:
        for run_id in range(1, args.n_runs + 1):
            run_dir = results_root / case.sweep / case.name / f"run_{run_id:02d}"
            prepare_run_dir(run_dir, args.overwrite)
            benchmark = {
                "sweep": case.sweep,
                "parameter": case.parameter,
                "parameter_value": case.value,
                "repeat": run_id,
                "n_warm": args.n_warm,
                "threads": args.threads,
                "cpu_list": args.cpu_list,
                "sample_interval": args.sample_interval,
                "thread_env": {k: str(args.threads) for k in THREAD_ENV_KEYS},
            }
            updates = normalize_case_updates(case.fluid_updates, case.solid_updates, case.coupling_updates)
            configs, manifest, run_config_dir = prepare_case(
                case.name, updates, study_name=f"time_complexity/{case.sweep}", config_dir=config_dir,
                run_dir=run_dir, notes={"benchmark": benchmark},
            )
            (run_dir / "benchmark_metadata.yaml").write_text(yaml.safe_dump(benchmark, sort_keys=False), encoding="utf-8")
            if args.dry_run:
                manifest["status"] = "dry_run"
                write_manifest(run_dir, manifest)
                print(f"[time_complexity] dry run: wrote configs + manifest for {case.sweep}/{case.name} run {run_id}: {run_dir}")
                continue
            print(f"[time_complexity] prepared {case.sweep}/{case.name} run {run_id}: {run_dir}")
            coupling_csv = run_dir / "results" / "coupling" / "coupling_history.csv"
            try:
                wall, peak = run_monitored(["bash", "run.sh"], REPO_ROOT, run_dir / "run.log", run_dir / "memory_samples.csv",
                                           coupling_csv, args.threads, args.cpu_list, args.sample_interval, run_config_dir)
            except subprocess.CalledProcessError as exc:
                manifest["status"] = "failed"
                manifest["returncode"] = exc.returncode
                write_manifest(run_dir, manifest)
                raise
            manifest["status"] = "completed"
            write_manifest(run_dir, manifest)
            row = aggregate_run(run_dir, configs, args.n_warm, wall, peak, case.sweep, case.parameter, case.value,
                                run_id, args.threads, args.cpu_list)
            raw_rows.append(row)
            fieldnames = sorted({k for r in raw_rows for k in r})
            with raw_csv.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(raw_rows)
            write_aggregate(raw_rows, agg_csv)
            print(f"[time_complexity] completed {case.name} run {run_id}")
            split_text = ", ".join(
                f"{name}={row[f't_{name}_s']:.3f}s ({row[f'frac_{name}']:.1%})" for name in (*PHASES, "other")
            )
            print(
                f"[time_complexity] post-warm-up totals ({row['n_benchmark_steps']} steps): step wall="
                f"{row['t_benchmark_s']:.3f}s = {split_text}; solid sub-timers as share of solid_step: "
                + ", ".join(f"{n}={row.get(f'solidfrac_{n}', math.nan):.1%}" for n in SOLID_COMPONENT_COLUMNS)
                + f"; process wall={row['wall_total_s']:.3f}s"
            )

    if raw_rows:
        print(f"Raw benchmark data: {raw_csv}")
        print(f"Aggregated summary: {agg_csv}")


if __name__ == "__main__":
    main()

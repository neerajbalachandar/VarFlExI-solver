#!/usr/bin/env python3
"""Time-complexity benchmark of the coupled VarFlExI solver (paper Sec. 4.2 / 5.1).

Reads the sets of ``cases.yaml`` (same format as every study, see
``studies/common/run_study.py``) and runs every case ``repeats`` times through
the repository ``run.sh`` with

* fixed thread counts (``--threads``, default 1, applied to OMP/OpenBLAS/MKL/
  VECLIB/NUMEXPR/Julia) and an optional CPU pin list (``--cpu-list``, taskset);
* a background thread that samples the PSS (fallback RSS) of the whole process
  tree every ``--sample-interval`` s, independent of solver output (AUDIT F53);
* a per-run ``benchmark_run.json`` with the post-warm-up per-component costs.

Each repeat is its own case directory ``results/<set>/<case>_rep<k>/`` with the
usual ``config/``, ``run_manifest.yaml``, ``run.log`` and ``results/`` (so
``varflexi_post.load_set`` reads it), plus ``memory_samples.csv``,
``benchmark_metadata.yaml`` and ``benchmark_run.json``.  Set-level files:
``results/<set>/benchmark_runs.csv`` (one row per repeat) and
``benchmark_summary.csv`` (mean, std and 95 % t-interval over repeats).

Timing model (``coupling/coupling_history.csv``; one row per coupled step):

* ``step_wall`` = ``coupler_step_wall_time``.  Fluid and solid run serially, so
  the step splits into the disjoint components

    fluid_advance      ``fluid_advance_between_callbacks_time``: FLOWUnsteady
                       step between two callbacks = kinematic geometry hook +
                       VLM solve + wake shedding + rVPM/FMM advance
                       (+ VTK output, switched off here with nsteps_save)
    fluid_callback     ``fluid_step_time``: force extraction (VPM velocity at
                       the control points, Kutta-Joukowski panel forces,
                       payload assembly)
    solid_solve        ``solid_solve_time``: generalized-alpha Newton solve
    force_transfer     ``force_transfer_apply_time``: fluid -> structure (CRM/RBF)
    geometry_transfer  ``geometry_transfer_apply_time``: structure -> fluid
    solid_io           ``solid_io_time``: XDMF/PVD output of the plate
    solid_post         solid_step_time - (the four solid timers above): stress/
                       strain projections, energies, state sampling
    coupler_other      step_wall - fluid_advance - fluid_callback - solid_step:
                       socket exchange, JSON encode/decode, coupler processing

  ``frac_*`` are shares of step_wall and sum to one.  The coupler's own stage
  timers (``wait_for_*``, ``server_*``) are kept as ``mean_wait_*`` columns.
* Warm-up: rows with step <= ``warmup_steps`` (Julia JIT compilation of the
  first steps) are excluded.  Start-up is reported separately:
  ``t_launch_to_first_step_s`` (process start to the first coupled row: Julia
  package loading/compilation, FEniCS mesh/space setup, transfer-operator
  setup), the operator setup times from ``coupling_run_metadata.json``, and
  ``t_warmup_steps_s``.

Usage (from studies/time_complexity, inside the environment of ../common/env.sh)::

    python benchmark.py --list
    python benchmark.py --set smoke
    python benchmark.py --set scaling_nspan --threads 1 --cpu-list 2-5 --resume
    python benchmark.py --set smoke --aggregate-only     # re-read finished runs
"""

from __future__ import annotations

import argparse
import copy
import csv
import fnmatch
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
from pathlib import Path
from typing import Any

import yaml

STUDY_DIR = Path(__file__).resolve().parent
COMMON = STUDY_DIR.parent / "common"
sys.path.insert(0, str(COMMON))

import run_case as rc  # noqa: E402
from run_study import load_spec  # noqa: E402

REPO_ROOT = rc.REPO_ROOT
THREAD_ENV_KEYS = [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "JULIA_NUM_THREADS",
]
STEP_WALL = "coupler_step_wall_time"
# Disjoint components of one coupled step: name -> CSV column (None = derived).
COMPONENTS = {
    "fluid_advance": "fluid_advance_between_callbacks_time",
    "fluid_callback": "fluid_step_time",
    "solid_solve": "solid_solve_time",
    "force_transfer": "force_transfer_apply_time",
    "geometry_transfer": "geometry_transfer_apply_time",
    "solid_io": "solid_io_time",
    "solid_post": None,      # solid_step_time - the four solid timers
    "coupler_other": None,   # step_wall - fluid_advance - fluid_callback - solid_step
}
SOLID_STEP = "solid_step_time"
SOLID_PARTS = ("solid_solve", "force_transfer", "geometry_transfer", "solid_io")
COUPLER_STAGES = (
    "wait_for_solid_geometry_time",
    "server_send_geometry_time",
    "wait_for_fluid_force_time",
    "server_force_processing_time",
    "server_send_force_time",
    "wait_for_solid_diagnostic_time",
)
SETUP_METADATA_KEYS = {
    "setup_crm_force_s": "crm_force_operator_setup_time_s",
    "setup_rbf_force_s": "rbf_force_operator_setup_time_s",
    "setup_rbf_geometry_s": "rbf_geometry_operator_setup_time_s",
    "setup_crm_geometry_s": "crm_geometry_operator_setup_time_s",
}
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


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


def memory_bytes_for_pid(pid: int) -> tuple[int, int | None, str]:
    """(RSS, PSS, comm) in bytes.  PSS splits shared pages between processes."""
    rss, comm = 0, ""
    try:
        fields = Path(f"/proc/{pid}/statm").read_text().split()
        rss = int(fields[1]) * os.sysconf("SC_PAGE_SIZE")
        comm = Path(f"/proc/{pid}/comm").read_text().strip()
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
    return rss, pss, comm


def process_tree_memory(root_pid: int) -> dict[str, Any]:
    """Process-tree totals plus the julia (fluid) and python (solid + coupler) shares."""
    out = {"rss": 0, "pss": 0, "pss_ok": True, "n": 0, "pss_julia": 0, "pss_python": 0}
    for pid in descendants(root_pid):
        rss, pss, comm = memory_bytes_for_pid(pid)
        out["rss"] += rss
        out["n"] += 1
        if pss is None:
            out["pss_ok"] = False
            continue
        out["pss"] += pss
        if comm.startswith("julia"):
            out["pss_julia"] += pss
        elif comm.startswith("python"):
            out["pss_python"] += pss
    return out


def read_last_row(coupling_csv: Path) -> tuple[int, float]:
    """(step, particle_count) of the last complete CSV row, reading only the file tail."""
    try:
        with coupling_csv.open("rb") as f:
            header = f.readline().decode("utf-8", errors="replace").strip().split(",")
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 65536))
            lines = f.read().decode("utf-8", errors="replace").splitlines()
    except OSError:
        return -1, math.nan
    try:
        ip = header.index("particle_count")
    except ValueError:
        ip = None
    for line in reversed(lines):
        parts = line.split(",")
        if len(parts) != len(header):
            continue
        try:
            step = int(float(parts[0]))
        except ValueError:
            continue
        npart = numeric(parts[ip]) if ip is not None else math.nan
        return step, npart
    return -1, math.nan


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
        self.peak: dict[str, Any] = {"bytes": 0, "metric": "pss", "elapsed_s": 0.0, "step": -1, "phase": "setup"}
        self.first_step_elapsed: float = math.nan
        self.error: str | None = None

    def run(self) -> None:
        try:
            with self.sample_csv.open("w", newline="", encoding="utf-8") as sf:
                writer = csv.DictWriter(sf, fieldnames=[
                    "elapsed_s", "rss_mib", "pss_mib", "pss_julia_mib", "pss_python_mib", "n_processes",
                    "step", "particle_count", "phase"])
                writer.writeheader()
                while True:
                    self.sample(writer)
                    sf.flush()
                    if self.stop_event.wait(self.interval):
                        break
        except Exception as exc:  # never kill the benchmark because of the sampler
            self.error = f"{type(exc).__name__}: {exc}"

    def sample(self, writer: csv.DictWriter) -> None:
        mem = process_tree_memory(self.root_pid)
        elapsed = time.perf_counter() - self.start_time
        step, npart = read_last_row(self.coupling_csv)
        phase = "setup" if step < 1 else "simulation"
        if step >= 1 and not math.isfinite(self.first_step_elapsed):
            self.first_step_elapsed = elapsed
        mib = 1.0 / 1048576.0
        pss = mem["pss"] if mem["pss_ok"] else None
        writer.writerow({
            "elapsed_s": f"{elapsed:.4f}",
            "rss_mib": f"{mem['rss'] * mib:.3f}",
            "pss_mib": "" if pss is None else f"{pss * mib:.3f}",
            "pss_julia_mib": "" if pss is None else f"{mem['pss_julia'] * mib:.3f}",
            "pss_python_mib": "" if pss is None else f"{mem['pss_python'] * mib:.3f}",
            "n_processes": mem["n"],
            "step": step,
            "particle_count": "" if not math.isfinite(npart) else int(npart),
            "phase": phase,
        })
        value, metric = (pss, "pss") if pss is not None else (mem["rss"], "rss")
        if value > int(self.peak["bytes"]):
            self.peak = {"bytes": value, "metric": metric, "elapsed_s": elapsed, "step": step, "phase": phase}


# --------------------------------------------------------------------------
# Launch
# --------------------------------------------------------------------------
def fixed_env(threads: int, run_config_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    for key in THREAD_ENV_KEYS:
        env[key] = str(threads)
    env["PYTHONPATH"] = f"{REPO_ROOT}:{env.get('PYTHONPATH', '')}"
    env["VARFLEXI_BENCHMARK"] = "1"
    env["VARFLEXI_CONFIG_DIR"] = str(run_config_dir)
    return env


def run_monitored(run_dir: Path, run_config_dir: Path, threads: int, cpu_list: str | None,
                  sample_interval: float, quiet: bool) -> dict[str, Any]:
    env = fixed_env(threads, run_config_dir)
    launch = ["bash", "run.sh"]
    if cpu_list:
        launch = ["taskset", "-c", cpu_list, *launch]
    coupling_csv = run_dir / "results" / "coupling" / "coupling_history.csv"
    start = time.perf_counter()
    with (run_dir / "run.log").open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(launch, cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
        sampler = MemorySampler(proc.pid, sample_interval, run_dir / "memory_samples.csv", coupling_csv, start)
        sampler.start()
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                if not quiet:
                    print(line, end="")
                log.write(line)
            rc_ = proc.wait()
        finally:
            sampler.stop_event.set()
            sampler.join(timeout=10.0)
    wall = time.perf_counter() - start
    if sampler.error:
        warnings.warn(f"memory sampler failed: {sampler.error}")
    if rc_ != 0:
        raise subprocess.CalledProcessError(rc_, launch)
    return {"wall_total_s": wall, "peak": sampler.peak, "t_launch_to_first_step_s": sampler.first_step_elapsed}


# --------------------------------------------------------------------------
# Aggregation of one run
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


def column(header: list[str], rows: list[dict[str, str]], name: str) -> list[float]:
    """Per-row values; a missing column raises instead of silently summing to 0 (AUDIT F6)."""
    if name not in header:
        raise KeyError(f"column '{name}' not in coupling_history.csv header")
    return [numeric(r.get(name)) for r in rows]


def component_series(header: list[str], rows: list[dict[str, str]]) -> dict[str, list[float]]:
    """Per-step values of every disjoint component and of step_wall."""
    s = {name: column(header, rows, col) for name, col in COMPONENTS.items() if col is not None}
    solid_step = column(header, rows, SOLID_STEP)
    wall = column(header, rows, STEP_WALL)
    s["solid_post"] = [st - math.fsum(s[p][i] for p in SOLID_PARTS) for i, st in enumerate(solid_step)]
    s["coupler_other"] = [w - s["fluid_advance"][i] - s["fluid_callback"][i] - solid_step[i]
                          for i, w in enumerate(wall)]
    s["solid_step"] = solid_step
    s["step_wall"] = wall
    return s


def load_metadata(run_results: Path) -> dict[str, Any]:
    path = run_results / "coupling" / "coupling_run_metadata.json"
    if not path.exists():
        warnings.warn(f"{path} is missing: setup times and n_structural_dof are unavailable")
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def problem_size(configs: dict[str, dict[str, Any]], particle_counts: list[float],
                 keep: list[bool], metadata: dict[str, Any]) -> dict[str, Any]:
    fluid, solid, coupling = configs["fluid"], configs["solid"], configs["coupling"]
    n_span = int(fluid["n_span"])
    n_chord = int(fluid.get("n_chord", 1))
    nx, ny = int(solid["nx"]), int(solid["ny"])
    n_dof = metadata.get("n_structural_dof")
    if n_dof is not None:
        n_dof, src = int(n_dof), "solid V.dim() (coupling_run_metadata.json)"
    else:
        n_dof, src = 5 * (2 * nx + 1) * (2 * ny + 1), "formula 5(2nx+1)(2ny+1)"
        warnings.warn(f"n_structural_dof not in coupling_run_metadata.json; using {src}")
    kept = [n for n, k in zip(particle_counts, keep) if k and math.isfinite(n)]
    allc = [n for n in particle_counts if math.isfinite(n)]
    return {
        "dt": float(coupling["total_time"]) / int(coupling["n_steps"]),
        "n_steps": int(coupling["n_steps"]),
        "n_span": n_span,
        "n_chord": n_chord,
        "nx": nx,
        "ny": ny,
        "n_structural_dof": n_dof,
        "n_structural_dof_source": src,
        "particles_per_step": int(fluid["particles_per_step"]),
        "force_ramp_iters": int(solid.get("force_ramp_iters", 1)),
        "geometric_nonlinearity": bool(solid.get("geometric_nonlinearity", True)),
        "force_transfer_mode": coupling.get("force_transfer_mode"),
        "displacement_transfer_mode": coupling.get("displacement_transfer_mode"),
        "fmm_p": fluid.get("p"), "fmm_ncrit": fluid.get("ncrit"), "fmm_theta": fluid.get("theta"),
        "fmm_autotune_p": fluid.get("autotune_p"), "fmm_autotune_ncrit": fluid.get("autotune_ncrit"),
        "n_particles_final": allc[-1] if allc else math.nan,
        "n_particles_mean_measured": statistics.fmean(kept) if kept else math.nan,
        "n_particles_max": max(allc) if allc else math.nan,
    }


def aggregate_run(run_dir: Path, configs: dict[str, dict[str, Any]], warm: int, launch: dict[str, Any],
                  meta: dict[str, Any]) -> dict[str, Any]:
    run_results = run_dir / "results"
    header, rows = read_csv(run_results / "coupling" / "coupling_history.csv")
    if not rows:
        raise RuntimeError(f"{run_dir}: coupling_history.csv has no rows")
    if "fluid_time_s" not in header or STEP_WALL not in header:
        raise RuntimeError(f"{run_dir}: legacy coupling_history.csv schema; rerun with the current coupler")
    metadata = load_metadata(run_results)
    steps = [int(numeric(r.get("step"), -1)) for r in rows]
    series = component_series(header, rows)
    keep, n_dropped = [], 0
    last = max(steps)
    for i, step in enumerate(steps):
        # The last step has no structure -> fluid transfer and no following
        # fluid advance (geometry_transfer_apply_time is empty): not a full step.
        if step <= warm or step == last:
            keep.append(False)
            continue
        ok = all(math.isfinite(series[c][i]) for c in (*COMPONENTS, "step_wall"))
        keep.append(ok)
        n_dropped += 0 if ok else 1
    if n_dropped:
        warnings.warn(f"{run_dir}: dropped {n_dropped} post-warm-up row(s) with missing timings")
    n_bench = sum(keep)
    tot = {c: math.fsum(v for v, k in zip(series[c], keep) if k) for c in (*COMPONENTS, "solid_step", "step_wall")}
    t_wall = tot["step_wall"]
    for c in ("coupler_other", "solid_post"):
        if tot[c] < -1.0e-3 * max(t_wall, 1e-12):
            warnings.warn(f"{run_dir}: derived component {c} is negative ({tot[c]:.3e} s): timers overlap")
    all_wall = [w for w in series["step_wall"] if math.isfinite(w)]
    warm_wall = math.fsum(w for w, s in zip(series["step_wall"], steps) if s <= warm and math.isfinite(w))
    particle_counts = column(header, rows, "particle_count") if "particle_count" in header else [math.nan] * len(rows)
    newton = column(header, rows, "newton_iterations") if "newton_iterations" in header else []
    out: dict[str, Any] = {
        **meta,
        "run_dir": str(run_dir),
        "n_warm": warm,
        "n_rows": len(rows),
        "n_benchmark_steps": n_bench,
        "n_dropped_rows": n_dropped,
        "wall_total_s": launch.get("wall_total_s", math.nan),
        "t_launch_to_first_step_s": launch.get("t_launch_to_first_step_s", math.nan),
        "t_warmup_steps_s": warm_wall,
        "t_all_steps_s": math.fsum(all_wall),
        "t_benchmark_s": t_wall,
        "mean_step_s": t_wall / n_bench if n_bench else math.nan,
        "median_step_s": statistics.median([w for w, k in zip(series["step_wall"], keep) if k]) if n_bench else math.nan,
        "mean_newton_iterations": statistics.fmean([v for v, k in zip(newton, keep) if k and math.isfinite(v)])
        if newton and n_bench else math.nan,
    }
    out["t_startup_overhead_s"] = out["wall_total_s"] - out["t_all_steps_s"]
    for key, meta_key in SETUP_METADATA_KEYS.items():
        out[key] = numeric(metadata.get(meta_key))
    peak = launch.get("peak") or {}
    out.update({
        "m_peak_mib": numeric(peak.get("bytes")) / 1048576.0,
        "m_peak_metric": peak.get("metric", ""),
        "t_peak_s": peak.get("elapsed_s", math.nan),
        "n_step_peak": peak.get("step", -1),
        "phase_peak": peak.get("phase", ""),
    })
    out.update(problem_size(configs, particle_counts, keep, metadata))
    for c in (*COMPONENTS, "solid_step"):
        out[f"t_{c}_s"] = tot[c]
        out[f"mean_{c}_step_s"] = tot[c] / n_bench if n_bench else math.nan
        if c != "solid_step":
            out[f"frac_{c}"] = tot[c] / t_wall if t_wall > 0 else math.nan
    for stage in COUPLER_STAGES:
        if stage in header:
            vals = column(header, rows, stage)
            out[f"mean_{stage}_s"] = (math.fsum(v for v, k in zip(vals, keep) if k) / n_bench) if n_bench else math.nan
    return out


# --------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------
def merge_updates(common: dict[str, Any], case: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out = {}
    for group in ("fluid", "solid", "coupling"):
        merged = dict((common or {}).get(group) or {})
        merged.update(case.get(group) or {})
        out[group] = merged
    return out


def expand(spec: dict[str, Any], set_name: str, repeats_override: int | None) -> list[dict[str, Any]]:
    body = spec["sets"][set_name]
    common = copy.deepcopy(spec.get("common") or {})
    for group, upd in (body.get("common") or {}).items():
        common.setdefault(group, {}).update(upd or {})
    repeats = int(repeats_override or body.get("repeats", spec.get("repeats", 3)))
    warm = int(body.get("warmup_steps", spec.get("warmup_steps", 10)))
    runs = []
    for case in body["cases"]:
        updates = merge_updates(common, case)
        n_steps = int(updates["coupling"].get("n_steps", 0) or 0)
        if n_steps and warm >= n_steps:
            raise ValueError(f"{set_name}/{case['name']}: warmup_steps={warm} >= n_steps={n_steps}")
        for k in range(1, repeats + 1):
            runs.append({
                "set": set_name,
                "case": str(case["name"]),
                "repeat": k,
                "run_name": f"{case['name']}_rep{k}",
                "updates": updates,
                "warm": warm,
                "notes": {"set_description": body.get("description", ""), **(case.get("notes") or {})},
            })
    return runs


# --------------------------------------------------------------------------
# Set summaries
# --------------------------------------------------------------------------
def mean_ci(values: list[float]) -> tuple[float, float, float, int]:
    vals = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    if not vals:
        return math.nan, math.nan, math.nan, 0
    m = statistics.fmean(vals)
    if len(vals) < 2:
        return m, math.nan, math.nan, len(vals)
    sd = statistics.stdev(vals)
    half = T95.get(len(vals) - 1, 1.96) * sd / math.sqrt(len(vals))
    return m, sd, half, len(vals)


def write_rows(rows: list[dict[str, Any]], path: Path) -> None:
    fields: list[str] = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


SIZE_COLS = ("dt", "n_steps", "n_span", "nx", "ny", "n_structural_dof", "particles_per_step", "force_ramp_iters",
             "n_particles_final", "n_particles_mean_measured", "n_benchmark_steps", "n_warm", "threads", "cpu_list")


def write_summary(rows: list[dict[str, Any]], path: Path) -> None:
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(r["case"], []).append(r)
    metric_cols = [c for c in rows[0] if c.startswith(("t_", "mean_", "median_", "setup_", "frac_", "m_peak_mib"))
                   or c == "wall_total_s"]
    out = []
    for case, rs in groups.items():
        rec: dict[str, Any] = {"set": rs[0]["set"], "case": case, "n_repeats": len(rs)}
        rec.update({c: rs[0].get(c) for c in SIZE_COLS})
        for c in metric_cols:
            m, sd, half, _ = mean_ci([numeric(r.get(c)) for r in rs])
            rec[f"{c}_mean"], rec[f"{c}_std"], rec[f"{c}_ci95"] = m, sd, half
        out.append(rec)
    write_rows(out, path)


def system_info() -> dict[str, Any]:
    info: dict[str, Any] = {"hostname": platform.node(), "platform": platform.platform(),
                            "python": platform.python_version(), "logical_cpus": os.cpu_count()}
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                info["cpu_model"] = line.split(":", 1)[1].strip()
                break
        mem = Path("/proc/meminfo").read_text().splitlines()[0].split()
        info["mem_total_gib"] = round(int(mem[1]) / 1048576.0, 1)
    except OSError:
        pass
    try:
        info["julia_version"] = subprocess.run(["julia", "--version"], capture_output=True, text=True,
                                               timeout=60).stdout.strip()
    except Exception:  # noqa: BLE001
        info["julia_version"] = "unknown"
    return info


def loadavg() -> list[float]:
    try:
        return [float(x) for x in Path("/proc/loadavg").read_text().split()[:3]]
    except OSError:
        return []


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", default=str(STUDY_DIR / "cases.yaml"))
    ap.add_argument("--set", dest="sets", action="append", default=None, help="set to run (repeatable; 'all')")
    ap.add_argument("--only", action="append", default=None, help="glob on case names (repeatable)")
    ap.add_argument("--repeats", type=int, default=None, help="override the set's repeat count")
    ap.add_argument("--threads", type=int, default=1, help="threads for BLAS/OpenMP/Julia (default 1)")
    ap.add_argument("--cpu-list", default=None, help="taskset CPU list, e.g. 2-5 (default: no pinning)")
    ap.add_argument("--sample-interval", type=float, default=0.25, help="memory sampling interval [s]")
    ap.add_argument("--results-root", default=str(STUDY_DIR / "results"))
    ap.add_argument("--baseline", default=None, help="override the baseline config directory")
    ap.add_argument("--dry-run", action="store_true", help="write configs + manifests only")
    ap.add_argument("--resume", action="store_true", help="skip runs whose benchmark_run.json exists")
    ap.add_argument("--overwrite", action="store_true", help="delete and rerun existing run directories")
    ap.add_argument("--aggregate-only", action="store_true", help="only re-aggregate finished runs")
    ap.add_argument("--keep-going", action="store_true", help="continue after a failed run")
    ap.add_argument("--quiet", action="store_true", help="do not echo solver output (still written to run.log)")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)

    spec_path = Path(a.spec).resolve()
    spec = load_spec(spec_path)
    baseline = Path(a.baseline).resolve() if a.baseline else (spec_path.parent / spec.get("baseline", "../common/baseline")).resolve()
    results_root = Path(a.results_root).resolve()

    if a.list:
        for name, body in spec["sets"].items():
            print(f"{name}: {body.get('description', '').strip()}")
            print(f"    repeats={body.get('repeats', spec.get('repeats', 3))} "
                  f"warmup_steps={body.get('warmup_steps', spec.get('warmup_steps', 10))}")
            for case in body["cases"]:
                print(f"    {case['name']}")
        return 0

    wanted = a.sets or spec.get("default_sets") or list(spec["sets"])
    if "all" in wanted:
        wanted = list(spec["sets"])
    unknown = [s for s in wanted if s not in spec["sets"]]
    if unknown:
        ap.error(f"unknown set(s) {unknown}; available: {list(spec['sets'])}")

    sysinfo = system_info() if not a.aggregate_only else {}
    failures: list[str] = []
    for set_name in wanted:
        set_dir = results_root / rc.sanitize_name(set_name)
        rows: list[dict[str, Any]] = []
        for run in expand(spec, set_name, a.repeats):
            if a.only and not any(fnmatch.fnmatch(run["case"], p) for p in a.only):
                continue
            run_dir = set_dir / rc.sanitize_name(run["run_name"])
            result_json = run_dir / "benchmark_run.json"
            if a.aggregate_only or (a.resume and result_json.exists()):
                if result_json.exists():
                    meta = yaml.safe_load((run_dir / "benchmark_metadata.yaml").read_text())
                    launch = json.loads(result_json.read_text()).get("launch", {})
                    configs = rc.load_configs(run_dir / "config")
                    rows.append(aggregate_run(run_dir, configs, int(meta["n_warm"]), launch,
                                              _row_meta(run, meta)))
                    json_dump(result_json, {"launch": launch, "row": rows[-1]})
                    print(f"[{set_name}] {run['run_name']}: aggregated existing run")
                elif a.aggregate_only:
                    print(f"[{set_name}] {run['run_name']}: no benchmark_run.json, skipped")
                    continue
                if a.resume or a.aggregate_only:
                    continue
            rc.prepare_run_dir(run_dir, a.overwrite or a.resume)
            bench = {
                "set": set_name, "case": run["case"], "repeat": run["repeat"], "n_warm": run["warm"],
                "threads": a.threads, "cpu_list": a.cpu_list or "", "sample_interval_s": a.sample_interval,
                "thread_env": {k: str(a.threads) for k in THREAD_ENV_KEYS},
                "system": sysinfo, "loadavg_before": loadavg(),
            }
            configs, manifest, run_config_dir = rc.prepare_case(
                run["run_name"], run["updates"], study_name=f"time_complexity/{set_name}", config_dir=baseline,
                run_dir=run_dir, notes={**run["notes"], "benchmark": bench},
            )
            if a.dry_run:
                manifest["status"] = "dry_run"
                rc.write_manifest(run_dir, manifest)
                (run_dir / "benchmark_metadata.yaml").write_text(yaml.safe_dump(bench, sort_keys=False))
                print(f"[{set_name}] dry run: {run_dir}")
                continue
            print(f"[{set_name}] running {run['run_name']} (threads={a.threads}, cpu_list={a.cpu_list or '-'}, "
                  f"loadavg={bench['loadavg_before']})", flush=True)
            try:
                launch = run_monitored(run_dir, run_config_dir, a.threads, a.cpu_list, a.sample_interval, a.quiet)
            except subprocess.CalledProcessError as exc:
                manifest["status"] = "failed"
                manifest["returncode"] = exc.returncode
                rc.write_manifest(run_dir, manifest)
                failures.append(f"{set_name}/{run['run_name']}: exit {exc.returncode}")
                print(f"[{set_name}] {run['run_name']} FAILED; see {run_dir / 'run.log'}", file=sys.stderr)
                if a.keep_going:
                    continue
                break
            bench["loadavg_after"] = loadavg()
            (run_dir / "benchmark_metadata.yaml").write_text(yaml.safe_dump(bench, sort_keys=False))
            manifest["status"] = "completed"
            manifest["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())
            rc.write_manifest(run_dir, manifest)
            row = aggregate_run(run_dir, configs, run["warm"], launch, _row_meta(run, bench))
            json_dump(result_json, {"launch": launch, "row": row})
            rows.append(row)
            print(f"[{set_name}] {run['run_name']}: {row['n_benchmark_steps']} timed steps, "
                  f"mean step {row['mean_step_s']:.3f} s = "
                  + ", ".join(f"{c} {row[f'frac_{c}']:.1%}" for c in COMPONENTS)
                  + f"; start-up {row['t_launch_to_first_step_s']:.1f} s; peak {row['m_peak_mib']:.0f} MiB "
                  f"{row['m_peak_metric'].upper()}; wall {row['wall_total_s']:.1f} s", flush=True)
        if rows:
            set_dir.mkdir(parents=True, exist_ok=True)
            write_rows(rows, set_dir / "benchmark_runs.csv")
            write_summary(rows, set_dir / "benchmark_summary.csv")
            print(f"[{set_name}] wrote {set_dir / 'benchmark_runs.csv'} and benchmark_summary.csv")
        if failures and not a.keep_going:
            break
    if failures:
        print("\nFailed runs:\n  " + "\n  ".join(failures), file=sys.stderr)
        return 1
    return 0


def _row_meta(run: dict[str, Any], bench: dict[str, Any]) -> dict[str, Any]:
    return {"set": run["set"], "case": run["case"], "repeat": run["repeat"], "threads": bench.get("threads"),
            "cpu_list": bench.get("cpu_list", ""), "loadavg_before_1min": (bench.get("loadavg_before") or [math.nan])[0],
            "loadavg_after_1min": (bench.get("loadavg_after") or [math.nan])[0]}


def json_dump(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, default=lambda o: str(o), allow_nan=True), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())

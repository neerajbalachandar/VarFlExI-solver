#!/usr/bin/env python3
"""Plot coupling diagnostics from one or more coupling_history.csv files.

Examples
--------
python studies/common/plot_coupling_diagnostics.py results/run/coupling/coupling_history.csv
python studies/common/plot_coupling_diagnostics.py rbf/coupling_history.csv crm/coupling_history.csv \
    --labels RBF CRM --output-dir plots/transfer_comparison

Current schema (time convention in coupling_run_metadata.json): row k holds the
fluid force at ``fluid_time_s`` = (k-1) dt and the diagnostics of solid step k,
which integrates [t_(k-1), t_k] (``solid_interval_end_s``).  All plots use
``fluid_time_s`` as the time axis.  The interface energy balance is read from
``interface_energy_history.csv`` next to the CSV (cumulative fluid-side work
vs solid-side work and the cumulative relative defect).

Legacy files (``time`` column, ``incremental_work_*`` columns) are still read,
with a warning: their time label step*dt is converted to the fluid time
(step-1)*dt, the solid-message timers/CP errors (which used to arrive one row
late) are shifted back one row, and the incremental_work_* "work audit" is
plotted only as a labelled legacy metric - it was an algebraic identity
(about 1e-16 for any transfer operator, AUDIT F14), not an energy balance.
The raw CSVs are never modified.
"""

from __future__ import annotations

import argparse
import csv
import warnings
from pathlib import Path

import matplotlib

# File-only plots must not depend on a desktop/Tk installation.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LEGACY_WORK_COLUMNS = (
    "incremental_work_Wf",
    "incremental_work_Ws",
    "incremental_work_defect",
    "incremental_work_relative_error",
)
ENERGY_FILENAME = "interface_energy_history.csv"
# Old column name -> current name (AUDIT F40: step-to-step changes are increments, not residuals/errors).
COLUMN_ALIASES = {
    "fluid_force_update_relative_error": "force_relative_increment",
    "force_relative_error": "force_relative_increment",
    "force_residual": "force_increment",
    "geometry_relative_error": "geometry_relative_increment",
    "geometry_residual": "geometry_increment",
}
# In legacy files these were sent with the geometry message *after* the
# force-transfer audit, so they appear one CSV row later than their solid step.
LEGACY_SHIFTED = (
    "geometry_transfer_apply_time",
    "solid_solve_time",
    "solid_io_time",
    "solid_step_time",
    "cp_geometry_rms_error",
    "cp_geometry_max_error",
    "cp_geometry_relative_rms_error",
    "cp_geometry_reference_rms",
    "cp_chord_representation_rms_error",
    "cp_geometry_mapping_rms_error",
)


def _read_numeric_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} contains no data rows")
    out: dict[str, np.ndarray] = {}
    for key in rows[0]:
        values = []
        for row in rows:
            try:
                values.append(float(row.get(key, "nan")))
            except (TypeError, ValueError):
                values.append(np.nan)
        out[key] = np.asarray(values, dtype=float)
    return out


def read_csv(path: Path) -> dict[str, np.ndarray]:
    """Read a coupling history and normalise it to the current schema."""
    out = _read_numeric_csv(path)
    if "step" not in out:
        raise ValueError(f"{path} is missing required column 'step'")
    legacy = "fluid_time_s" not in out
    if legacy:
        if "time" not in out:
            raise ValueError(f"{path} has neither 'fluid_time_s' nor legacy 'time'")
        warnings.warn(
            f"{path}: legacy coupling history (no fluid_time_s). Converting the step*dt label to the fluid "
            "time (step-1)*dt and shifting solid-message columns back one row."
        )
        step = out["step"]
        out["fluid_time_s"] = np.where(step > 0, out["time"] * (step - 1.0) / np.where(step > 0, step, 1.0), np.nan)
        for column in LEGACY_SHIFTED:
            if column in out:
                out[column] = np.r_[out[column][1:], np.nan]
    for old, new in COLUMN_ALIASES.items():
        if old in out and new not in out:
            warnings.warn(f"{path}: using legacy column '{old}' for '{new}'")
            out[new] = out[old]
    out["_legacy"] = np.asarray([legacy])
    return out


def is_legacy(data: dict[str, np.ndarray]) -> bool:
    return bool(data["_legacy"][0])


def aligned(data: dict[str, np.ndarray], column: str) -> np.ndarray:
    """Column on the fluid_time_s axis (NaN if absent).  Legacy shifts are done in read_csv."""
    values = data.get(column)
    if values is None:
        return np.full_like(data["fluid_time_s"], np.nan)
    return values


def read_energy(csv_path: Path, explicit: Path | None = None) -> dict[str, np.ndarray] | None:
    path = explicit or csv_path.parent / ENERGY_FILENAME
    if not path.exists():
        return None
    data = _read_numeric_csv(path)
    for required in ("t_end_s", "cum_work_fluid_J", "cum_work_solid_J", "cum_relative_defect"):
        if required not in data:
            raise ValueError(f"{path} is missing required column '{required}'")
    return data


def finite(values: np.ndarray) -> np.ndarray:
    return values[np.isfinite(values)]


def positive_for_log(values: np.ndarray, floor: float = 1.0e-18) -> np.ndarray:
    return np.where(np.isfinite(values), np.maximum(np.abs(values), floor), np.nan)


def ewma(values: np.ndarray, span: int) -> np.ndarray:
    """Exponentially weighted moving average, preserving missing-data gaps.

    ``span`` uses the standard convention alpha = 2 / (span + 1).  The
    average restarts after a NaN rather than bridging an unavailable sample.
    """
    if span < 1:
        raise ValueError("EWMA span must be at least one")
    alpha = 2.0 / (span + 1.0)
    result = np.full_like(values, np.nan, dtype=float)
    previous = np.nan
    for index, value in enumerate(values):
        if not np.isfinite(value):
            previous = np.nan
            continue
        previous = value if not np.isfinite(previous) else alpha * value + (1.0 - alpha) * previous
        result[index] = previous
    return result


def save(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(output_dir / f"{stem}.png", dpi=220)
    fig.savefig(output_dir / f"{stem}.pdf")
    plt.close(fig)


def plot_work(runs: list[tuple[str, dict[str, np.ndarray]]], energies: list[dict[str, np.ndarray] | None],
              output_dir: Path, ewma_span: int) -> None:
    """Interface energy balance: cumulative fluid vs solid work and the relative defect."""
    current = [(label, energy) for (label, _), energy in zip(runs, energies) if energy is not None]
    if current:
        fig, axis = plt.subplots(figsize=(8.2, 4.4))
        for label, energy in current:
            line, = axis.plot(energy["t_end_s"], energy["cum_work_fluid_J"], label=f"{label}: fluid side $W_f$")
            axis.plot(energy["t_end_s"], energy["cum_work_solid_J"], "--", color=line.get_color(),
                      label=f"{label}: solid side $W_s$")
        axis.set_xlabel("time [s]")
        axis.set_ylabel("cumulative interface work [J]")
        axis.set_title("Interface energy balance (fluid force x fluid point motion vs solid f.dq)")
        axis.grid(True, alpha=0.25)
        axis.legend(ncol=2, fontsize=8)
        save(fig, output_dir, "01_interface_work")

        fig, axis = plt.subplots(figsize=(8.2, 4.4))
        for label, energy in current:
            axis.semilogy(energy["t_end_s"], positive_for_log(energy["cum_relative_defect"]), label=label)
        axis.set_xlabel("time [s]")
        axis.set_ylabel(r"$|W_f-W_s|/\sum|F||\Delta x|$ (cumulative)")
        axis.set_title("Cumulative relative interface-energy defect")
        axis.grid(True, which="both", alpha=0.25)
        axis.legend(fontsize=8)
        save(fig, output_dir, "02_cumulative_relative_energy_defect")

    legacy = [(label, data) for (label, data), energy in zip(runs, energies)
              if energy is None and all(c in data for c in LEGACY_WORK_COLUMNS)]
    for label, _ in legacy:
        warnings.warn(
            f"{label}: no {ENERGY_FILENAME}; plotting the legacy incremental_work_* metric, which is an "
            "adjoint identity (about 1e-16 for any operator, AUDIT F14) and not an energy balance"
        )
    if legacy:
        fig, axis = plt.subplots(figsize=(8.2, 4.4))
        for label, data in legacy:
            raw = positive_for_log(data["incremental_work_relative_error"])
            axis.semilogy(data["fluid_time_s"], raw, color="0.65", alpha=0.28, linewidth=0.65)
            axis.semilogy(data["fluid_time_s"], positive_for_log(ewma(raw, ewma_span)), label=f"{label}: EWMA ({ewma_span})")
        axis.set_xlabel("fluid time [s]")
        axis.set_ylabel("legacy incremental_work_relative_error")
        axis.set_title("LEGACY metric: algebraic identity, not an interface energy balance (AUDIT F14)")
        axis.grid(True, which="both", alpha=0.25)
        axis.legend(fontsize=8)
        save(fig, output_dir, "02_legacy_incremental_work_identity")
    missing = [label for (label, data), energy in zip(runs, energies)
               if energy is None and not all(c in data for c in LEGACY_WORK_COLUMNS)]
    for label in missing:
        warnings.warn(f"{label}: no {ENERGY_FILENAME} next to the CSV; interface energy not plotted")


def plot_balance(runs: list[tuple[str, dict[str, np.ndarray]]], output_dir: Path, ewma_span: int) -> None:
    fig, axis = plt.subplots(figsize=(8.2, 4.4))
    for label, data in runs:
        time = data["fluid_time_s"]
        raw_force = positive_for_log(data.get("force_transfer_relative_error", np.nan))
        axis.semilogy(time, raw_force, color="0.65", alpha=0.28, linewidth=0.65)
        axis.semilogy(time, positive_for_log(ewma(raw_force, ewma_span)), label=f"{label}: EWMA ({ewma_span})")
    axis.set_xlabel("fluid time [s]")
    axis.set_ylabel("relative force residual")
    axis.set_title(f"Global force conservation (EWMA span = {ewma_span}; raw trace in gray)")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend(fontsize=8)
    save(fig, output_dir, "03_relative_force_residual")

    fig, axis = plt.subplots(figsize=(8.2, 4.4))
    for label, data in runs:
        axis.semilogy(
            data["fluid_time_s"], positive_for_log(data.get("moment_transfer_relative_error", np.nan)), label=label
        )
    axis.set_xlabel("fluid time [s]")
    axis.set_ylabel("relative moment residual")
    axis.set_title("Global moment conservation")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend(fontsize=8)
    save(fig, output_dir, "04_relative_moment_residual")


def plot_timing(runs: list[tuple[str, dict[str, np.ndarray]]], output_dir: Path) -> None:
    fig, axes = plt.subplots(len(runs), 1, figsize=(9, 3.0 * len(runs)), sharex=False)
    axes = np.atleast_1d(axes)
    for axis, (label, data) in zip(axes, runs):
        time = data["fluid_time_s"]
        series = {
            "F→S load transfer": aligned(data, "force_transfer_apply_time"),
            "S→F geometry transfer": aligned(data, "geometry_transfer_apply_time"),
            "solid nonlinear solve": aligned(data, "solid_solve_time"),
            "solid output": aligned(data, "solid_io_time"),
            "fluid callback": aligned(data, "fluid_step_time"),
            "fluid advance between callbacks": aligned(
                data, "fluid_advance_between_callbacks_time"
            ),
            "solid step (all solid-side work)": aligned(data, "solid_step_time"),
            "coupler step wall time": aligned(data, "coupler_step_wall_time"),
        }
        for name, values in series.items():
            axis.plot(time, values, label=name, linewidth=1.0)
        axis.set_title(f"Per-step measured compute times — {label}")
        axis.set_xlabel("fluid time [s]")
        axis.set_ylabel("wall time [s]")
        axis.set_yscale("log")
        axis.grid(True, which="both", alpha=0.25)
        axis.legend(fontsize=8, ncol=2)
    save(fig, output_dir, "07_component_timing")


def plot_displacement_transfer_error(runs: list[tuple[str, dict[str, np.ndarray]]], output_dir: Path) -> None:
    """Plot S->F displacement-transfer error at control points.

    New runs provide the direct structural-field vs reconstructed geometry
    error at CPs. Older files only contain the fluid geometry echo check; it
    is plotted as a clearly labelled legacy proxy, not as the CP error.
    """
    if not any(
        "cp_geometry_rms_error" in data or "geometry_transfer_relative_error" in data
        for _, data in runs
    ):
        return
    fig, axis = plt.subplots(figsize=(8.2, 4.4))
    for label, data in runs:
        time = data["fluid_time_s"]
        if "cp_geometry_rms_error" in data:
            axis.semilogy(time, positive_for_log(aligned(data, "cp_geometry_rms_error")), label=f"{label}: RMS")
        if "cp_geometry_max_error" in data:
            axis.semilogy(time, positive_for_log(aligned(data, "cp_geometry_max_error")), "--", label=f"{label}: max")
    axis.set_xlabel("fluid time [s]")
    axis.set_ylabel("CP geometry error [m]")
    axis.set_title("Solid-to-fluid displacement reconstruction at control points")
    axis.grid(True, which="both", alpha=0.25)
    handles, labels = axis.get_legend_handles_labels()
    if handles:
        axis.legend(fontsize=8)
    if not any("cp_geometry_rms_error" in data for _, data in runs):
        axis.text(0.5, 0.5, "CP displacement error was not logged in this legacy CSV.", transform=axis.transAxes, ha="center", va="center")
    save(fig, output_dir, "05_cp_displacement_error")

    if any(
        "cp_chord_representation_rms_error" in data or "cp_geometry_mapping_rms_error" in data
        for _, data in runs
    ):
        fig, axis = plt.subplots(figsize=(8.2, 4.4))
        for label, data in runs:
            time = data["fluid_time_s"]
            if "cp_geometry_rms_error" in data:
                axis.semilogy(
                    time,
                    positive_for_log(aligned(data, "cp_geometry_rms_error")),
                    label=f"{label}: total",
                )
            if "cp_chord_representation_rms_error" in data:
                axis.semilogy(
                    time,
                    positive_for_log(aligned(data, "cp_chord_representation_rms_error")),
                    "--",
                    label=f"{label}: LE/TE representation floor",
                )
            if "cp_geometry_mapping_rms_error" in data:
                axis.semilogy(
                    time,
                    positive_for_log(aligned(data, "cp_geometry_mapping_rms_error")),
                    ":",
                    label=f"{label}: geometry-map component",
                )
        axis.set_xlabel("fluid time [s]")
        axis.set_ylabel("RMS displacement error [m]")
        axis.set_title("CP geometry-error decomposition")
        axis.grid(True, which="both", alpha=0.25)
        axis.legend(fontsize=8)
        save(fig, output_dir, "05b_cp_geometry_error_decomposition")

    fig, axis = plt.subplots(figsize=(8.2, 4.4))
    for label, data in runs:
        time = data["fluid_time_s"]
        if "cp_geometry_relative_rms_error" in data:
            axis.semilogy(time, positive_for_log(aligned(data, "cp_geometry_relative_rms_error")), label=label)
        elif "geometry_transfer_relative_error" in data:
            axis.semilogy(
                time,
                positive_for_log(data["geometry_transfer_relative_error"]),
                label=f"{label}: legacy fluid-geometry echo",
            )
    axis.set_xlabel("fluid time [s]")
    axis.set_ylabel("relative displacement-transfer error")
    axis.set_title("Relative solid-to-fluid displacement reconstruction error")
    axis.grid(True, which="both", alpha=0.25)
    handles, labels = axis.get_legend_handles_labels()
    if handles:
        axis.legend(fontsize=8)
    save(fig, output_dir, "06_relative_cp_displacement_error")


def plot_timing_comparison(runs: list[tuple[str, dict[str, np.ndarray]]], output_dir: Path) -> None:
    labels = []
    values = []
    for run_label, data in runs:
        for component, column in (
            ("F→S", "force_transfer_apply_time"),
            ("S→F", "geometry_transfer_apply_time"),
            ("solid solve", "solid_solve_time"),
            ("fluid callback", "fluid_step_time"),
            ("fluid advance", "fluid_advance_between_callbacks_time"),
            ("solid step", "solid_step_time"),
            ("step wall", "coupler_step_wall_time"),
        ):
            sample = finite(aligned(data, column))
            if sample.size:
                labels.append(f"{run_label}\n{component}")
                values.append(sample)
    fig, axis = plt.subplots(figsize=(max(8, 0.95 * len(labels)), 4.8))
    axis.boxplot(values, showfliers=False)
    axis.set_xticks(np.arange(1, len(labels) + 1), labels, rotation=35, ha="right")
    axis.set_yscale("log")
    axis.set_ylabel("wall time [s]")
    axis.set_title("Timing distribution comparison (median and interquartile range)")
    axis.grid(True, axis="y", which="both", alpha=0.25)
    save(fig, output_dir, "10_timing_distribution")


def plot_solver_health(runs: list[tuple[str, dict[str, np.ndarray]]], output_dir: Path) -> None:
    fig, axis = plt.subplots(figsize=(8.2, 4.4))
    for label, data in runs:
        time = data["fluid_time_s"]
        if "newton_iterations" in data:
            axis.plot(time, data["newton_iterations"], label=label)
    axis.set_xlabel("fluid time [s]")
    axis.set_ylabel("nonlinear iterations")
    axis.set_title("Solid nonlinear-solver iterations")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend(fontsize=8)
    save(fig, output_dir, "08_newton_iterations")

    fig, axis = plt.subplots(figsize=(8.2, 4.4))
    for label, data in runs:
        time = data["fluid_time_s"]
        if "newton_relative_residual" in data:
            axis.semilogy(time, positive_for_log(data["newton_relative_residual"]), label=label)
    axis.set_xlabel("fluid time [s]")
    axis.set_ylabel("relative residual")
    axis.set_title("Solid nonlinear-solver relative residual")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend(fontsize=8)
    save(fig, output_dir, "09_newton_relative_residual")


def plot_orchestrator_stages(runs: list[tuple[str, dict[str, np.ndarray]]], output_dir: Path) -> None:
    """Plot scheduler stages; these are not presented as network latency."""
    columns = (
        ("wait: solid geometry", "wait_for_solid_geometry_time"),
        ("send: geometry", "server_send_geometry_time"),
        ("wait: fluid force", "wait_for_fluid_force_time"),
        ("server force processing", "server_force_processing_time"),
        ("send: force", "server_send_force_time"),
        ("wait: solid diagnostic", "wait_for_solid_diagnostic_time"),
    )
    if not any(column in data for _, data in runs for _, column in columns):
        return
    fig, axes = plt.subplots(len(runs), 1, figsize=(9, 3.0 * len(runs)), sharex=False)
    for axis, (label, data) in zip(np.atleast_1d(axes), runs):
        for title, column in columns:
            if column in data:
                axis.plot(data["fluid_time_s"], data[column], label=title, linewidth=1.0)
        axis.set_yscale("log")
        axis.set_xlabel("fluid time [s]")
        axis.set_ylabel("orchestrator stage [s]")
        axis.set_title(f"Coupling-server scheduling stages — {label}")
        axis.grid(True, which="both", alpha=0.25)
        axis.legend(fontsize=8, ncol=2)
    save(fig, output_dir, "11_orchestrator_stage_timing")


def write_summary(runs: list[tuple[str, dict[str, np.ndarray]]], output_dir: Path) -> None:
    metrics = [
        "cum_interface_relative_defect",
        "interface_work_defect_J",
        "force_relative_increment",
        "force_transfer_relative_error",
        "moment_transfer_relative_error",
        "force_transfer_apply_time",
        "geometry_transfer_apply_time",
        "solid_solve_time",
        "solid_io_time",
        "solid_step_time",
        "fluid_step_time",
        "fluid_advance_between_callbacks_time",
        "coupler_step_wall_time",
        "cp_geometry_rms_error",
        "cp_geometry_max_error",
        "cp_geometry_relative_rms_error",
        "cp_geometry_reference_rms",
        "cp_chord_representation_rms_error",
        "cp_geometry_mapping_rms_error",
        "wait_for_solid_geometry_time",
        "server_send_geometry_time",
        "wait_for_fluid_force_time",
        "server_force_processing_time",
        "server_send_force_time",
        "wait_for_solid_diagnostic_time",
    ]
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "metric", "count", "mean", "median", "p95", "max"])
        for label, data in runs:
            for metric in metrics:
                values = finite(aligned(data, metric))
                if values.size:
                    writer.writerow([
                        label, metric, len(values), np.mean(values), np.median(values),
                        np.percentile(values, 95), np.max(values),
                    ])
    (output_dir / "timing_scope.txt").write_text(
        "Measured timing definitions\n"
        "==========================\n"
        "coupler_step_wall_time: wall time of one coupler loop iteration (one coupled step). Fluid and solid run\n"
        "serially, so it equals fluid_advance_between_callbacks_time + fluid_step_time + solid_step_time + other\n"
        "(socket exchange and coupler bookkeeping). Only these four phases are disjoint.\n"
        "fluid_advance_between_callbacks_time: rVPM/FMM advance between consecutive callbacks. (The old\n"
        "fluid_interstep_time was the same quantity under another name.)\n"
        "fluid_step_time: force/diagnostic work inside the coupling callback, excluding the socket exchange.\n"
        "solid_step_time: all solid-side work of one step; it contains the sub-timers below.\n"
        "  solid_solve_time: nonlinear structural solve only.\n"
        "  force_transfer_apply_time: fluid CP/panel loads -> solid nodal loads only.\n"
        "  geometry_transfer_apply_time: solid interface displacement -> fluid LE/TE geometry only.\n"
        "  solid_io_time: solid field-output writes only.\n"
        "  These sub-timers are parts of solid_step_time and must not be added to the phases.\n"
        "wait_for_* fields are scheduler-stage durations. They include peer computation and blocking I/O and are\n"
        "not pure network latency. Pure one-way latency needs synchronized endpoint clocks or packet-level tracing.\n"
        "Legacy CSVs (no fluid_time_s): solid-message timers were shifted back one row to their own step;\n"
        "coupler_step_wall_time is absent there.\n",
        encoding="utf-8",
    )


def write_geometry_accuracy_summary(runs: list[tuple[str, dict[str, np.ndarray]]], output_dir: Path) -> None:
    """Write table-ready geometry metrics with a stable space-time normalization."""
    components = (
        ("total CP geometry reconstruction", "cp_geometry_rms_error"),
        ("LE/TE chordwise representation floor", "cp_chord_representation_rms_error"),
        ("geometry-map component", "cp_geometry_mapping_rms_error"),
    )
    with (output_dir / "geometry_accuracy_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "run", "metric", "count", "mean_rms_m", "p95_rms_m", "max_rms_m",
            "global_relative_l2",
        ])
        for label, data in runs:
            reference = aligned(data, "cp_geometry_reference_rms")
            for metric_name, column in components:
                if column not in data:
                    continue
                error = aligned(data, column)
                valid = np.isfinite(error) & np.isfinite(reference)
                sample = error[np.isfinite(error)]
                if not sample.size:
                    continue
                denominator = float(np.sum(reference[valid] ** 2))
                global_relative_l2 = (
                    float(np.sqrt(np.sum(error[valid] ** 2) / denominator))
                    if denominator > 1.0e-32 else float("nan")
                )
                writer.writerow([
                    label, metric_name, sample.size, np.mean(sample),
                    np.percentile(sample, 95), np.max(sample), global_relative_l2,
                ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+", type=Path, help="one or more coupling-history CSV files")
    parser.add_argument("--labels", nargs="*", help="labels matching CSV order")
    parser.add_argument("--output-dir", type=Path, default=Path("plots/coupling_diagnostics"))
    parser.add_argument(
        "--energy-csv", nargs="*", type=Path, default=None,
        help=f"interface energy CSVs matching CSV order (default: {ENERGY_FILENAME} next to each CSV)",
    )
    parser.add_argument(
        "--ewma-span", type=int, default=25,
        help="samples in the EWMA span for relative work-defect and force-residual plots (default: 25)",
    )
    args = parser.parse_args()
    if args.labels and len(args.labels) != len(args.csv):
        parser.error("--labels must contain exactly one label per CSV")
    if args.ewma_span < 1:
        parser.error("--ewma-span must be at least one")
    labels = args.labels or [path.stem for path in args.csv]
    if args.energy_csv and len(args.energy_csv) != len(args.csv):
        parser.error("--energy-csv must contain exactly one path per CSV")
    runs = [(label, read_csv(path)) for label, path in zip(labels, args.csv)]
    energy_paths = args.energy_csv or [None] * len(args.csv)
    energies = [read_energy(path, explicit) for path, explicit in zip(args.csv, energy_paths)]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_work(runs, energies, args.output_dir, args.ewma_span)
    plot_balance(runs, args.output_dir, args.ewma_span)
    plot_displacement_transfer_error(runs, args.output_dir)
    plot_timing(runs, args.output_dir)
    plot_timing_comparison(runs, args.output_dir)
    plot_solver_health(runs, args.output_dir)
    plot_orchestrator_stages(runs, args.output_dir)
    write_summary(runs, args.output_dir)
    write_geometry_accuracy_summary(runs, args.output_dir)
    print(f"Wrote plots and summary to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

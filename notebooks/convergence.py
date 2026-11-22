from pathlib import Path
import json
import math
import os
import re
import warnings

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import yaml


# ------------------- GLOBAL CONFIGURATION -------------------
# Choose one setting or "all": "dt", "pperstep", "dy_fluid", "dx_dy", "all"
SETTINGS = ["dt","pperstep","dy_fluid"]  # <<< CHANGE HERE

# Empty lists include all matching cases.
SELECTED_DT = []
SELECTED_PARTICLES_PER_STEP = []
SELECTED_N_SPAN = []
SELECTED_NX = []
SELECTED_NY = []

BASE = Path("/media/dysco/New Volume/Neeraj/varflexi solver/publish_result/results_solver/")
OUTPUT_DIR = Path(__file__).resolve().parent / "plots" / "convergence"

# Spanwise station (y/b) at which the sectional load per unit span is compared
# across cases.  Comparing the force on the outermost strip is meaningless
# across an n_span sweep: it scales as 1/n_span and its centre moves (AUDIT F28).
ETA_PROBE = 0.95

# ------------------- COLOUR SCHEME -------------------
# Edit these hex values to change the colours used across all plots.
COLOUR_SCHEME = {
    "series": [
        "#0b70b9",  # blue
        "#c71919",  # red
        "#1ca21c",  # green
        "#d1813a",  # orange
        
        "#9467bd",  # purple
        "#17becf",  # cyan
        "#8c564b",  # brown
        "#e377c2",  # pink
        "#7f7f7f",  # gray
        "#bcbd22",  # olive
    ],
    "single_tip": "#2C5596",
    "single_force": "#8A3FFC",
    "marker_face": "white",
}


def series_color(index):
    return COLOUR_SCHEME["series"][index % len(COLOUR_SCHEME["series"])]

CASE_PATTERNS = {
    "dt": re.compile(r"^dt_(?P<dt>[0-9.eE+-]+)$"),
    "pperstep": re.compile(r"^particles_step_(?P<particles_per_step>\d+)$"),
    "dy_fluid": re.compile(r"^n_span_(?P<n_span>\d+)$"),
    "dx_dy": re.compile(r"^n_x_(?P<nx>\d+)_n_y_(?P<ny>\d+)$"),
}

SWEEP_DIRS = {
    "dt": "dt",
    "pperstep": "pperstep",
    "dy_fluid": "dy_fluid",
    "dx_dy": "dx_dy_solid",
}

LABEL_KEYS = {
    "dt": "dt",
    "pperstep": "particles_per_step",
    "dy_fluid": "n_span",
    "dx_dy": "case_label",
}

# dt and particles/step change sigma = lambda U dt / p too: they are combined
# refinement paths at fixed lambda, not pure temporal convergence (AUDIT F17).
LABEL_NAMES = {
    "dt": r"dt (fixed $\lambda$)",
    "pperstep": r"particles/step (fixed $\lambda$)",
    "dy_fluid": r"$n_{\mathrm{span}}$",
    "dx_dy": "case",
}


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 8,
    "axes.labelsize": 9,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_yaml(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing run config {path}; refusing to fall back to the live repo config or hard-coded scales"
        )
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


def case_configs(case_dir):
    return (
        load_yaml(case_dir / "config" / "fluid_params.yaml"),
        load_yaml(case_dir / "config" / "solid_params.yaml"),
        load_yaml(case_dir / "config" / "coupling_params.yaml"),
    )


def case_scales(case_dir):
    """Reference scales from the case's own saved configs (AUDIT F63: no fallbacks)."""
    fluid, solid, coupling = case_configs(case_dir)
    root_chord = float(solid["root_chord"])
    tip_chord = float(solid.get("tip_chord", root_chord))
    span = float(solid["span"])
    c_ref = 0.5 * (root_chord + tip_chord)
    u_inf = float(fluid["vinf"])
    rho = float(fluid["rho"])
    total_time = float(coupling["total_time"])
    n_steps = int(coupling["n_steps"])
    dt = total_time / n_steps
    return {
        "aoa_deg": float(fluid["aoa_deg"]),
        "c_ref": c_ref,
        "u_inf": u_inf,
        "rho": rho,
        "span": span,
        "dt": dt,
        "q_inf": 0.5 * rho * u_inf * u_inf,
    }


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)


def load_tip_displacement(case_dir):
    path = case_dir / "results" / "solid" / "v18_reissner_mindlin_plate" / "solid_v18_diagnostics.csv"
    if not path.exists():
        matches = sorted((case_dir / "results").glob("solid/**/solid*_diagnostics.csv"))
        if matches:
            path = matches[0]
    if not path.exists():
        raise FileNotFoundError(f"Missing solid diagnostics CSV below {case_dir}")
    df = pd.read_csv(path)
    # Solid diagnostics: "time" is the end of solid step k (t_k), "u_tip" the tip deflection.
    # A substring search could pick a timing column such as solid_solve_time.
    time_col = "time" if "time" in df.columns else None
    tip_col = "u_tip" if "u_tip" in df.columns else None
    if time_col is None or tip_col is None:
        raise KeyError(f"Could not find time/tip columns in {path}: {df.columns.tolist()}")
    scales = case_scales(case_dir)
    return {
        "t_nd": df[time_col].to_numpy(dtype=float) * scales["u_inf"] / scales["c_ref"],
        "tip_nd": df[tip_col].to_numpy(dtype=float) / scales["c_ref"],
    }


def wind_axes(payload, scales, source):
    """Lift/drag unit vectors: from the JSONL row, else the configured AoA (never body axes)."""
    if "lift_direction" in payload and "drag_direction" in payload:
        lift_dir = np.asarray(payload["lift_direction"], dtype=float)
        drag_dir = np.asarray(payload["drag_direction"], dtype=float)
        return lift_dir, drag_dir
    alpha = math.radians(scales["aoa_deg"])
    if not scales.get("_warned_axes"):
        warnings.warn(
            f"{source}: no lift_direction/drag_direction in the JSONL (legacy run); using wind axes of the "
            f"configured aoa_deg = {scales['aoa_deg']} (freestream U[cos a, 0, sin a])"
        )
        scales["_warned_axes"] = True
    return (np.array([-math.sin(alpha), 0.0, math.cos(alpha)]),
            np.array([math.cos(alpha), 0.0, math.sin(alpha)]))


def fluid_time(payload, scales, source):
    """Time at which the fluid evaluated the forces of this row (AUDIT F12)."""
    value = payload.get("fluid_time_s")
    if value is not None and np.isfinite(float(value)):
        return float(value)
    step = int(payload["step"])
    if not scales.get("_warned_time"):
        warnings.warn(f"{source}: no fluid_time_s (legacy run); using (step-1)*dt for the force time")
        scales["_warned_time"] = True
    return (step - 1) * scales["dt"]


def force_grid(payload):
    # Raw fluid force (what the fluid computed); force_sent is the relaxed load applied to the solid.
    forces = np.asarray(payload.get("force_received", payload.get("force_sent", [])), dtype=float)
    if forces.size == 0:
        return None
    n_span = int(payload.get("n_span") or len(forces))
    n_chord = int(payload.get("n_chord") or 1)
    if forces.shape[0] != n_span * n_chord:
        n_span = forces.shape[0]
        n_chord = 1
    indexing = str(payload.get("indexing", "span-major"))
    if indexing == "chord-major":
        return forces.reshape((n_chord, n_span, 3)).transpose((1, 0, 2))
    return forces.reshape((n_span, n_chord, 3))


def load_force_json(case_dir):
    """Wind-axis load histories from the coupling JSONL.

    Sectional and total lift/drag are the projections of the panel forces on
    the lift/drag directions of each row (AUDIT F3).  Strip widths assume the
    uniform spanwise VLM discretisation used by setup.jl.
    """
    path = case_dir / "results" / "coupling" / "forces_sent_received_history.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Missing force JSONL: {path}")
    scales = case_scales(case_dir)
    source = str(path)
    profiles_lift = []
    profiles_drag = []
    total_cl = []
    total_cd = []
    probe_load = []
    t_nd = []
    eta = None
    ref_area = scales["c_ref"] * scales["span"]
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            payload = json.loads(line)
            grid = force_grid(payload)
            if grid is None:
                continue
            lift_dir, drag_dir = wind_axes(payload, scales, source)
            n_span = grid.shape[0]
            panel_forces = grid.sum(axis=1)
            strip_width = scales["span"] / max(n_span, 1)
            panel_area = scales["c_ref"] * strip_width
            denom = max(scales["q_inf"] * panel_area, 1.0e-16)
            lift_panels = panel_forces @ lift_dir
            drag_panels = panel_forces @ drag_dir
            profiles_lift.append(lift_panels / denom)
            profiles_drag.append(drag_panels / denom)
            total_cl.append(lift_panels.sum() / (scales["q_inf"] * ref_area))
            total_cd.append(drag_panels.sum() / (scales["q_inf"] * ref_area))
            if eta is None:
                eta = np.asarray(payload.get("eta_span", []), dtype=float)
                if eta.size != n_span:
                    eta = (np.arange(n_span, dtype=float) + 0.5) / n_span
            per_span = panel_forces / strip_width   # sectional force vector per unit span [N/m]
            probe = [np.interp(ETA_PROBE, eta, per_span[:, k]) for k in range(3)]
            probe_load.append(float(np.linalg.norm(probe)))
            t_nd.append(fluid_time(payload, scales, source) * scales["u_inf"] / scales["c_ref"])
    if not profiles_lift:
        raise RuntimeError(f"No force payloads found in {path}")
    return {
        "force_t_nd": np.asarray(t_nd, dtype=float),
        "probe_load": np.asarray(probe_load, dtype=float),
        "eta_span": eta,
        "cl": np.asarray(total_cl, dtype=float),
        "cd": np.asarray(total_cd, dtype=float),
        "cl_span": np.asarray(profiles_lift, dtype=float),
        "cd_span": np.asarray(profiles_drag, dtype=float),
    }


def discover_cases(setting):
    sweep_dir = BASE / SWEEP_DIRS[setting]
    if not sweep_dir.exists():
        raise FileNotFoundError(f"Sweep directory not found: {sweep_dir}")
    pattern = CASE_PATTERNS[setting]
    cases = []
    for case_dir in sweep_dir.iterdir():
        if not case_dir.is_dir():
            continue
        match = pattern.match(case_dir.name)
        if not match:
            continue
        meta = {}
        for key, value in match.groupdict().items():
            meta[key] = float(value) if key == "dt" else int(value)
        if setting == "dt" and SELECTED_DT and meta["dt"] not in SELECTED_DT:
            continue
        if setting == "pperstep" and SELECTED_PARTICLES_PER_STEP and meta["particles_per_step"] not in SELECTED_PARTICLES_PER_STEP:
            continue
        if setting == "dy_fluid" and SELECTED_N_SPAN and meta["n_span"] not in SELECTED_N_SPAN:
            continue
        if setting == "dx_dy":
            if SELECTED_NX and meta["nx"] not in SELECTED_NX:
                continue
            if SELECTED_NY and meta["ny"] not in SELECTED_NY:
                continue
            meta["case_label"] = f"nx={meta['nx']}, ny={meta['ny']}"
        cases.append((case_dir, meta))
    return sorted(cases, key=lambda item: tuple(item[1].values()))


def load_cases(setting):
    cases = discover_cases(setting)
    if not cases:
        raise RuntimeError(f"No cases found for {setting}")
    results = {}
    for case_dir, meta in cases:
        print(f"[{setting}] Processing {case_dir.name} ...")
        data = {}
        data.update(meta)
        try:
            data.update(load_tip_displacement(case_dir))
            data["has_tip"] = True
        except FileNotFoundError as exc:
            print(f"  Skipping tip displacement for {case_dir.name}: {exc}")
            data["t_nd"] = np.asarray([], dtype=float)
            data["tip_nd"] = np.asarray([], dtype=float)
            data["has_tip"] = False
        data.update(load_force_json(case_dir))
        data["case_dir"] = case_dir
        results[case_dir.name] = data
    return results


def sorted_cases(results, setting):
    key = LABEL_KEYS[setting]
    return sorted(results.items(), key=lambda item: item[1][key])


def label_for(data, setting):
    key = LABEL_KEYS[setting]
    return f"{LABEL_NAMES[setting]} = {data[key]}"


def save_show(fig, output_dir, name):
    fig.tight_layout()
    fig.savefig(output_dir / name, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_tip_overlay(results, setting, output_dir):
    cases = [(name, data) for name, data in sorted_cases(results, setting) if data.get("has_tip")]
    if not cases:
        print(f"[{setting}] No tip displacement data available; skipping overlay plot.")
        return
    fig, ax = plt.subplots(figsize=(4, 3), dpi=300)
    for idx, (_, data) in enumerate(cases):
        step = max(1, len(data["t_nd"]) // 30)
        ax.plot(data["t_nd"], data["tip_nd"], color=series_color(idx), linewidth=0.8,
                marker="o", markevery=step, markersize=2.5, markeredgewidth=0.3,
                markerfacecolor=COLOUR_SCHEME["marker_face"], label=label_for(data, setting))
    ax.set_xlabel(r"$tU_\infty/c_{\mathrm{ref}}$")
    ax.set_ylabel(r"$s_{\mathrm{tip}}/c_{\mathrm{ref}}$")
    style_axes(ax)
    ax.legend(frameon=False, loc="best", handletextpad=0.3, labelspacing=0.2)
    save_show(fig, output_dir, f"tip_disp_{setting}_overlay.pdf")


def plot_tip_subplots(results, setting, output_dir):
    cases = [(name, data) for name, data in sorted_cases(results, setting) if data.get("has_tip")]
    if not cases:
        print(f"[{setting}] No tip displacement data available; skipping subplot figure.")
        return
    fig, axes = plt.subplots(1, len(cases), figsize=(3.5 * len(cases), 3.5), dpi=300, sharex=True, sharey=True)
    axes = [axes] if len(cases) == 1 else axes.flatten()
    for ax, (_, data) in zip(axes, cases):
        ax.plot(data["t_nd"], data["tip_nd"], color=COLOUR_SCHEME["single_tip"], linewidth=0.8)
        ax.set_title(label_for(data, setting))
        ax.set_xlabel(r"$tU_\infty/c_{\mathrm{ref}}$")
        ax.set_ylabel(r"$s_{\mathrm{tip}}/c_{\mathrm{ref}}$")
        style_axes(ax)
    save_show(fig, output_dir, f"tip_disp_{setting}_subplots.pdf")


def plot_tip_force(results, setting, output_dir):
    fig, ax = plt.subplots(figsize=(4, 3), dpi=300)
    for idx, (_, data) in enumerate(sorted_cases(results, setting)):
        step = max(1, len(data["force_t_nd"]) // 30)
        ax.plot(data["force_t_nd"], data["probe_load"], color=series_color(idx), linewidth=0.8,
                marker="o", markevery=step, markersize=2.5, markeredgewidth=0.3,
                markerfacecolor=COLOUR_SCHEME["marker_face"], label=label_for(data, setting))
    ax.set_xlabel(r"$tU_\infty/c_{\mathrm{ref}}$")
    ax.set_ylabel(rf"$\|\mathbf{{f}}'(y/b={ETA_PROBE:g})\|$ [N/m]")
    style_axes(ax)
    ax.legend(frameon=False, loc="best", handletextpad=0.3, labelspacing=0.2)
    save_show(fig, output_dir, f"section_load_eta{ETA_PROBE:g}_{setting}_overlay.pdf")


def plot_coeff_time(results, setting, coeff, output_dir):
    fig, ax = plt.subplots(figsize=(4, 3), dpi=300)

    for idx, (_, data) in enumerate(sorted_cases(results, setting)):
        step = max(1, len(data["force_t_nd"]) // 30)

        ax.plot(
            data["force_t_nd"],
            data[coeff],
            color=series_color(idx),
            linewidth=0.8,
            marker="o",
            markevery=step,
            markersize=2.5,
            markeredgewidth=0.3,
            markerfacecolor=COLOUR_SCHEME["marker_face"],
            label=label_for(data, setting),
        )

    ax.set_xlabel(r"$tU_\infty/c_{\mathrm{ref}}$")

    if coeff.lower() == "cl":
        ax.set_ylabel(r"$C_L$ (wind axes)")
    elif coeff.lower() == "cd":
        ax.set_ylabel(r"$C_D$ (wind axes)")
    else:
        ax.set_ylabel(rf"${coeff.upper()}$")

    style_axes(ax)
    ax.legend(
        frameon=False,
        loc="best",
        handletextpad=0.3,
        labelspacing=0.2,
    )

    save_show(fig, output_dir, f"{coeff}_{setting}_time.pdf")


def mean_span_profile(values):
    start = max(0, int(0.5 * values.shape[0]))
    return values[start:, :].mean(axis=0)


def plot_coeff_span(results, setting, coeff, output_dir):
    fig, ax = plt.subplots(figsize=(4, 3), dpi=300)
    profile_key = f"{coeff}_span"

    for idx, (_, data) in enumerate(sorted_cases(results, setting)):
        ax.plot(
            data["eta_span"],
            mean_span_profile(data[profile_key]),
            color=series_color(idx),
            linewidth=0.8,
            marker="o",
            markersize=2.5,
            markeredgewidth=0.3,
            markerfacecolor=COLOUR_SCHEME["marker_face"],
            label=label_for(data, setting),
        )

    ax.set_xlabel(r"$y/b$")

    if coeff.lower() == "cl":
        ax.set_ylabel(r"$\overline{C}_L(y/b)$")
    elif coeff.lower() == "cd":
        ax.set_ylabel(r"$\overline{C}_D(y/b)$")

    style_axes(ax)
    ax.legend(frameon=False, loc="best",
              handletextpad=0.3, labelspacing=0.2)
    save_show(fig, output_dir, f"{coeff}_{setting}_span.pdf")


def plot_dx_dy_existing(results, output_dir):
    unique_nx = sorted({data["nx"] for data in results.values()})
    unique_ny = sorted({data["ny"] for data in results.values()})
    nx_colors = {nx: series_color(i) for i, nx in enumerate(unique_nx)}
    for group_idx, ny_group in enumerate((unique_ny[:3], unique_ny[3:]), start=1):
        if not ny_group:
            continue
        fig, axes = plt.subplots(1, len(ny_group), figsize=(3.5 * len(ny_group), 3), dpi=300, sharex=True, sharey=True)
        axes = [axes] if len(ny_group) == 1 else axes
        for ax, ny in zip(axes, ny_group):
            for nx in unique_nx:
                case_name = f"n_x_{nx}_n_y_{ny}"
                if case_name not in results or not results[case_name].get("has_tip"):
                    continue
                data = results[case_name]
                step = max(1, len(data["t_nd"]) // 20)
                ax.plot(data["t_nd"], data["tip_nd"], color=nx_colors[nx], linewidth=0.8,
                        marker="o", markevery=step, markersize=2.5, markeredgewidth=0.3,
                        markerfacecolor=COLOUR_SCHEME["marker_face"], label=f"nx={nx}")
            ax.set_title(f"ny = {ny}")
            ax.set_xlabel(r"$tU_\infty/c_{\mathrm{ref}}$")
            ax.set_ylabel(r"$s_{\mathrm{tip}}/c_{\mathrm{ref}}$")
            style_axes(ax)
            ax.legend(frameon=False, loc="best", handletextpad=0.3, labelspacing=0.2)
        save_show(fig, output_dir, f"tip_disp_dx_dy_ny_group{group_idx}.pdf")
    ny_colors = {ny: series_color(i) for i, ny in enumerate(unique_ny)}
    for nx in unique_nx:
        fig, ax = plt.subplots(figsize=(4, 3), dpi=300)
        for ny in unique_ny:
            case_name = f"n_x_{nx}_n_y_{ny}"
            if case_name not in results or not results[case_name].get("has_tip"):
                continue
            data = results[case_name]
            step = max(1, len(data["t_nd"]) // 20)
            ax.plot(data["t_nd"], data["tip_nd"], color=ny_colors[ny], linewidth=0.8,
                    marker="o", markevery=step, markersize=2.5, markeredgewidth=0.3,
                    markerfacecolor=COLOUR_SCHEME["marker_face"], label=f"ny={ny}")
        ax.set_title(f"nx = {nx} (all ny)")
        ax.set_xlabel(r"$tU_\infty/c_{\mathrm{ref}}$")
        ax.set_ylabel(r"$s_{\mathrm{tip}}/c_{\mathrm{ref}}$")
        style_axes(ax)
        ax.legend(frameon=False, loc="best", handletextpad=0.3, labelspacing=0.2)
        save_show(fig, output_dir, f"tip_disp_dx_dy_nx_{nx}.pdf")


# Refinement measure h (smaller = finer) for the one-parameter sweeps.
REFINEMENT_H = {
    "dt": lambda meta: float(meta["dt"]),
    "pperstep": lambda meta: 1.0 / float(meta["particles_per_step"]),
    "dy_fluid": lambda meta: 1.0 / float(meta["n_span"]),
}


def _common_grid(cases, t_key):
    t0 = max(float(np.nanmin(d[t_key])) for _, d in cases)
    t1 = min(float(np.nanmax(d[t_key])) for _, d in cases)
    n = max(len(d[t_key]) for _, d in cases)
    return np.linspace(t0, t1, n) if t1 > t0 else None


def convergence_table(results, setting, output_dir):
    """Discrete differences against the finest level and the observed order (AUDIT F27).

    Every level is interpolated onto a common t U/c grid over the overlapping
    time window.  e_i = ||q_i - q_finest|| (L2 is RMS over the grid, Linf is the
    maximum).  With three successive levels at a constant ratio r, the observed
    order is p = ln(||q_1 - q_2|| / ||q_2 - q_3||) / ln r.
    """
    if setting not in REFINEMENT_H:
        print(f"[{setting}] no one-parameter refinement measure; skipping convergence table.")
        return
    rows = []
    quantities = (("tip_nd", "t_nd"), ("cl", "force_t_nd"), ("cd", "force_t_nd"), ("probe_load", "force_t_nd"))
    cases = sorted(results.items(), key=lambda item: -REFINEMENT_H[setting](item[1]))   # coarse -> fine
    for quantity, t_key in quantities:
        usable = [(name, d) for name, d in cases if len(d.get(quantity, [])) > 1]
        if len(usable) < 2:
            continue
        grid = _common_grid(usable, t_key)
        if grid is None:
            continue
        series = [np.interp(grid, d[t_key], d[quantity]) for _, d in usable]
        hs = [REFINEMENT_H[setting](d) for _, d in usable]
        finest = series[-1]
        for (name, _), h, q in zip(usable, hs, series):
            diff = q - finest
            rows.append({"quantity": quantity, "case": name, "h": h, "reference": usable[-1][0],
                         "L2_diff_vs_finest": float(np.sqrt(np.mean(diff ** 2))),
                         "Linf_diff_vs_finest": float(np.max(np.abs(diff))),
                         "t_nd_window": f"[{grid[0]:.4g}, {grid[-1]:.4g}]"})
        for i in range(len(series) - 2):
            r1, r2 = hs[i] / hs[i + 1], hs[i + 1] / hs[i + 2]
            e12 = float(np.sqrt(np.mean((series[i] - series[i + 1]) ** 2)))
            e23 = float(np.sqrt(np.mean((series[i + 1] - series[i + 2]) ** 2)))
            constant = abs(r1 - r2) <= 1.0e-6 * r1
            p_obs = math.log(e12 / e23) / math.log(r1) if constant and e12 > 0 and e23 > 0 and r1 > 1 else float("nan")
            rows.append({"quantity": quantity, "case": f"order[{usable[i][0]},{usable[i+1][0]},{usable[i+2][0]}]",
                         "h": hs[i + 2], "reference": "successive levels",
                         "L2_diff_vs_finest": float("nan"), "Linf_diff_vs_finest": float("nan"),
                         "observed_order_L2": p_obs,
                         "refinement_ratio": r1 if constant else f"non-constant ({r1:.3g}, {r2:.3g})",
                         "t_nd_window": f"[{grid[0]:.4g}, {grid[-1]:.4g}]"})
    if not rows:
        return
    table = pd.DataFrame(rows)
    table.to_csv(output_dir / f"convergence_table_{setting}.csv", index=False)
    print(table.to_string(index=False))


def run_setting(setting):
    output_dir = OUTPUT_DIR / setting
    output_dir.mkdir(parents=True, exist_ok=True)
    results = load_cases(setting)
    if setting == "dx_dy":
        plot_dx_dy_existing(results, output_dir)
    else:
        plot_tip_overlay(results, setting, output_dir)
        plot_tip_subplots(results, setting, output_dir)
    plot_tip_force(results, setting, output_dir)
    for coeff in ("cl", "cd"):
        plot_coeff_time(results, setting, coeff, output_dir)
        plot_coeff_span(results, setting, coeff, output_dir)
    convergence_table(results, setting, output_dir)


if __name__ == "__main__":
    for setting in SETTINGS:
        run_setting(setting)

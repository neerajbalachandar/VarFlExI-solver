from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import signal
from scipy.spatial import cKDTree


def config_number(path: Path, key: str, default: float) -> float:
    if not path.exists():
        return default
    match = re.search(rf"^\s*{re.escape(key)}\s*:\s*([-+0-9.eE]+)", path.read_text(), re.M)
    return float(match.group(1)) if match else default


def run_info(run_dir: Path) -> dict:
    """Scales, dt and gust forcing from the analysed run's own saved configs (AUDIT F29/F30/F63)."""
    cfg_dir = next((p for p in (run_dir / "config", run_dir / "results" / "config") if p.is_dir()), None)
    info = {"config_dir": cfg_dir, "dt": np.nan, "vinf": np.nan, "c_ref": np.nan,
            "gust_frequency_hz": np.nan, "gust_amplitude_m_s": np.nan}
    if cfg_dir is None:
        warnings.warn(f"{run_dir}: no saved config/ directory; run-dependent scales are NaN")
        return info
    def load(name):
        path = cfg_dir / name
        return (yaml.safe_load(path.read_text()) or {}) if path.exists() else {}
    fluid, solid, coupling = load("fluid_params.yaml"), load("solid_params.yaml"), load("coupling_params.yaml")
    try:
        info["dt"] = float(coupling["total_time"]) / int(coupling["n_steps"])
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        pass
    try:
        root = float(solid["root_chord"])
        info["c_ref"] = 0.5 * (root + float(solid.get("tip_chord", root)))
    except (KeyError, TypeError, ValueError):
        pass
    info["vinf"] = float(fluid.get("vinf", np.nan))
    info["gust_frequency_hz"] = float(fluid.get("freestream_frequency_hz", 0.0) or 0.0)
    amp = np.asarray(fluid.get("freestream_oscillation", [0.0, 0.0, 0.0]), dtype=float)
    info["gust_amplitude_m_s"] = float(np.linalg.norm(amp))
    return info


def coupling_time(cdf: pd.DataFrame, source) -> pd.Series:
    """Fluid-force time of each coupling row (AUDIT F12); legacy step*dt labels are shifted to (step-1)*dt."""
    if "fluid_time_s" in cdf:
        return cdf["fluid_time_s"].astype(float)
    if "time" in cdf and "step" in cdf:
        warnings.warn(f"{source}: legacy coupling history without fluid_time_s; using (step-1)*dt")
        step = cdf["step"].astype(float)
        return cdf["time"].astype(float) * (step - 1.0) / step.where(step > 0, 1.0)
    raise KeyError(f"{source}: no fluid_time_s or time column")


def xdmf_series(path: Path):
    """Read nodal vector/scalar attributes from temporal XDMF/HDF5."""
    root = ET.parse(path).getroot()
    grids = [g for g in root.iter() if g.tag.endswith("Grid") and g.attrib.get("GridType") != "Collection"]
    # Includes may be present in later time grids; the first grid has geometry.
    geom_item = next((x for x in grids[0].iter() if x.tag.endswith("DataItem") and "/geometry" in (x.text or "")), None) if grids else None
    if geom_item is None:
        raise ValueError(f"No mesh geometry DataItem in {path}")
    h5name, key = (geom_item.text or "").strip().split(":", 1)
    h5path = (path.parent / h5name).resolve()
    with h5py.File(h5path, "r") as h5:
        coords = h5[key][...]
        times, frames, field_names = [], [], []
        for grid in grids:
            ti = next((n for n in grid if n.tag.endswith("Time")), None)
            if ti is None:
                continue
            attr = next((n for n in grid if n.tag.endswith("Attribute")), None)
            if attr is None:
                continue
            item = next((n for n in attr.iter() if n.tag.endswith("DataItem")), None)
            if item is None or not item.text or ":" not in item.text:
                continue
            fn, ds = item.text.strip().split(":", 1)
            if Path(fn).name != h5path.name:
                continue
            frames.append(h5[ds][...])
            times.append(float(ti.attrib["Value"]))
            field_names.append(attr.attrib.get("Name", "field"))
    if not frames:
        raise ValueError(f"No time-series frames found in {path}")
    return np.asarray(times), coords, np.asarray(frames), field_names[0]


def nearest_nodes(coords):
    xy = np.asarray(coords)
    x, y = xy[:, 0], xy[:, 1]
    xmin, xmax, ymin, ymax = x.min(), x.max(), y.min(), y.max()
    chord, span = xmax - xmin, ymax - ymin
    def nearest(tx, ty):
        return int(np.argmin((x - tx) ** 2 + (y - ty) ** 2))
    # Plate axis convention in this repository: x is chord, y is span.
    return {
        "tip": nearest(xmin + 0.75 * chord, ymax),
        "mid": nearest(xmin + 0.50 * chord, ymin + 0.50 * span),
        "leading_edge": nearest(xmin, ymin + 0.50 * span),
        "root": nearest(xmin + 0.75 * chord, ymin),
    }


def structural_aoa_by_span(coords, displacement, span_fractions=(0.2, 0.4, 0.6, 0.8)):
    """Estimate deformation-induced section AoA from each deformed chord line.

    The XDMF stores (u, v, w) at nodes on the undeformed x-y plate. For each
    span station, use the leading/trailing edge nodes and calculate the chord
    pitch in the x-z plane. AoA contribution is minus that pitch, assuming
    the reference freestream is along +x. This is a geometric structural
    contribution; gust-induced changes in local flow direction are not included.
    """
    xy = np.asarray(coords, dtype=float)
    q = np.asarray(displacement, dtype=float)
    if xy.ndim != 2 or xy.shape[1] < 2 or q.ndim != 3 or q.shape[-1] < 3:
        raise ValueError(f"Expected XY coordinates and (time,node,3+) displacement; got {xy.shape} and {q.shape}")
    y0, y1 = float(np.min(xy[:, 1])), float(np.max(xy[:, 1]))
    unique_y = np.unique(xy[:, 1])
    histories = {}
    for fraction in span_fractions:
        target_y = y0 + float(fraction) * (y1 - y0)
        station_y = float(unique_y[np.argmin(np.abs(unique_y - target_y))])
        row_ids = np.flatnonzero(np.isclose(xy[:, 1], station_y, rtol=0.0, atol=max(1e-12, (y1-y0)*1e-10)))
        if len(row_ids) < 2:
            raise ValueError(f"Could not find a chordwise mesh row at span fraction {fraction:g}")
        le = int(row_ids[np.argmin(xy[row_ids, 0])])
        te = int(row_ids[np.argmax(xy[row_ids, 0])])
        chord_x = (xy[te, 0] + q[:, te, 0]) - (xy[le, 0] + q[:, le, 0])
        chord_z = q[:, te, 2] - q[:, le, 2]
        pitch_deg = np.degrees(np.arctan2(chord_z, chord_x))
        key = f"span_{int(round(float(fraction)*100)):02d}pct"
        histories[key] = {"pitch_deg": pitch_deg, "aoa_deg": -pitch_deg, "station_y_m": station_y}
    return histories


def finite_derivative(y, t):
    return np.gradient(y, t, axis=0, edge_order=2 if len(t) > 2 else 1)


def psd_metrics(x, dt):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 8 or not np.any(np.abs(x - np.mean(x)) > 0):
        return np.array([]), np.array([]), np.nan, np.nan
    f, p = signal.welch(x - np.mean(x), fs=1 / dt, nperseg=min(4096, len(x)))
    i = int(np.argmax(p[1:]) + 1) if len(p) > 1 else 0
    return f, p, float(f[i]) if i else np.nan, float(p[i]) if i else np.nan


def recurrence_metrics(x, max_points=1500):
    """Simple recurrence quantification with fixed 10%-distance threshold."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 20:
        return np.nan, np.nan, np.nan
    if len(x) > max_points:
        x = signal.resample(x, max_points)
    sd = np.std(x)
    if sd == 0:
        return 1.0, 1.0, 1.0
    z = (x - np.mean(x)) / sd
    # Delay embedding (m=3, tau=1), then recurrence matrix.
    n_emb = len(z) - 2
    emb = np.column_stack([z[i:i + n_emb] for i in range(3)])
    d = np.linalg.norm(emb[:, None, :] - emb[None, :, :], axis=2)
    r = d < 0.1 * np.sqrt(3)
    np.fill_diagonal(r, False)
    recurrence_rate = float(r.mean())
    # DET: recurrence points in diagonal lines at least 2 points long.
    diag_points = 0
    for k in range(-len(r) + 1, len(r)):
        diag = np.diag(r, k)
        if len(diag) < 2:
            continue
        padded = np.r_[False, diag, False].astype(int)
        changes = np.diff(padded)
        lengths = np.where(changes == -1)[0] - np.where(changes == 1)[0]
        diag_points += int(lengths[lengths >= 2].sum())
    det = diag_points / max(int(r.sum()), 1)
    # Laminar fraction: recurrence points in vertical lines >= 2.
    vertical = 0
    for col in r.T:
        padded = np.r_[False, col, False].astype(int)
        changes = np.diff(padded)
        lengths = np.where(changes == -1)[0] - np.where(changes == 1)[0]
        vertical += int(lengths[lengths >= 2].sum())
    lam = vertical / max(int(r.sum()), 1)
    return float(det), float(lam), recurrence_rate


def zero_one_test(x, c_count=40):
    """Gottwald-Melbourne 0-1 test; returns median K over deterministic c values."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 50:
        return np.nan
    x = (x - x.mean()) / (x.std() + 1e-30)
    n = len(x)
    # Avoid resonant c near zero and pi; deterministic reproducibility.
    cs = np.linspace(0.2, 2.8, c_count)
    ks = []
    j = np.arange(1, n // 10 + 1)
    for c in cs:
        phase = np.cumsum(x * 0 + c)  # phase n*c
        p = np.cumsum(x * np.cos(phase))
        q = np.cumsum(x * np.sin(phase))
        ms = np.array([np.mean((p[k:] - p[:-k]) ** 2 + (q[k:] - q[:-k]) ** 2) for k in j])
        if np.std(ms) > 0:
            ks.append(np.corrcoef(j, ms)[0, 1])
    return float(np.median(ks)) if ks else np.nan


def lyapunov_rosenstein(x, dt, max_points=2500):
    """Lightweight Rosenstein largest-exponent estimate (1/s), diagnostic only."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 100:
        return np.nan
    if len(x) > max_points:
        original_n = len(x)
        x = signal.resample(x, max_points)
        dt *= original_n / max_points
    # Normalize and use m=4, tau=2; exclude neighbors within one characteristic period.
    x = (x - x.mean()) / (x.std() + 1e-30)
    tau, m = 2, 4
    n = len(x) - (m - 1) * tau - 50
    if n < 50:
        return np.nan
    emb = np.column_stack([x[i * tau:i * tau + n] for i in range(m)])
    tree = cKDTree(emb)
    nn = np.full(n, -1, int)
    for i in range(n):
        for _, j in zip(*tree.query(emb[i], k=min(16, n))):
            if abs(int(j) - i) > max(10, int(0.02 / dt)):
                nn[i] = int(j); break
    valid = np.where(nn >= 0)[0]
    if len(valid) < 30:
        return np.nan
    horizon = min(40, n // 5)
    curve = np.zeros(horizon); count = np.zeros(horizon)
    for i in valid:
        upto = min(horizon, n - i, n - nn[i])
        if upto <= 1:
            continue
        dist = np.linalg.norm(emb[i:i + upto] - emb[nn[i]:nn[i] + upto], axis=1)
        curve[:upto] += np.log(np.maximum(dist, 1e-12)); count[:upto] += 1
    ok = count > 0
    meanlog = curve[ok] / count[ok]
    tt = np.arange(horizon)[ok] * dt
    fit = (tt >= 2 * dt) & (tt <= min(tt.max(), 0.05))
    if fit.sum() < 5:
        fit = np.arange(len(tt)) < min(12, len(tt))
    return float(np.polyfit(tt[fit], meanlog[fit], 1)[0]) if fit.sum() >= 3 else np.nan


def bursts(x, t, threshold_sigma=2.5):
    env = np.abs(signal.hilbert(np.asarray(x, float) - np.mean(x))) if len(x) >= 8 else np.abs(x)
    threshold = np.nanmean(env) + threshold_sigma * np.nanstd(env)
    ix, props = signal.find_peaks(env, height=threshold, distance=max(1, int(0.03 / np.median(np.diff(t)))))
    return env, t[ix], env[ix]


def add_row(rows, run, category, metric, value, units="", source="", status="ok", time=np.nan, frequency=np.nan):
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = np.nan
    rows.append({"run": run, "category": category, "metric": metric, "time_s": time, "frequency_hz": frequency,
                 "value": value, "units": units, "source": source, "status": status})


def plot_line(path, t, series, title, ylabel):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for label, y in series.items():
        ax.plot(t, y, label=label, lw=1)
    ax.set(xlabel="Time (s)", ylabel=ylabel, title=title)
    ax.grid(True, alpha=.25)
    if len(series) > 1: ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def analyze_run(run_dir: Path, args, rows):
    run = run_dir.name
    outdir = run_dir / "coupling"
    outdir.mkdir(parents=True, exist_ok=True)
    plots = outdir / "nonlinear_analysis_plots"
    plots.mkdir(exist_ok=True)
    transient = args.transient_fraction
    info = run_info(run_dir)
    # Poincare sampling and work per cycle need a forcing period: use --gust-frequency only when
    # given explicitly, else the run's own freestream_frequency_hz, and only if the gust has a
    # non-zero amplitude (AUDIT F29).
    if args.gust_frequency is not None:
        freq_gust = float(args.gust_frequency)
    elif info["gust_frequency_hz"] > 0 and info["gust_amplitude_m_s"] > 0:
        freq_gust = info["gust_frequency_hz"]
    else:
        freq_gust = np.nan
        add_row(rows, run, "run_metadata", "gust_forcing", np.nan, "", str(info["config_dir"]),
                "no gust forcing (zero frequency or amplitude): Poincare/work-per-cycle skipped")
    solid_files = list(run_dir.rglob("*.xdmf")) + list(run_dir.rglob("*.xmf"))
    solid_file = next((p for p in solid_files if "elastodynamics" in p.name.lower()), None)
    struct = None
    if solid_file:
        try:
            t, coords, state, field = xdmf_series(solid_file)
            order = np.argsort(t); t, state = t[order], state[order]
            # state fields in current writer: u,v,w,theta_x,theta_y
            nodes = nearest_nodes(coords)
            ncomp = state.shape[-1] if state.ndim == 3 else 1
            names = ["u", "v", "w", "rotation_x", "rotation_y"]
            signals = {}
            for loc, idx in nodes.items():
                for j in range(min(ncomp, len(names))):
                    signals[f"{loc}_{names[j]}"] = state[:, idx, j] if ncomp > 1 else state[:, idx]
            cut = int(len(t) * transient)
            ti = t[cut:]
            for name, val in signals.items():
                add_row(rows, run, "structure", name, np.nan, "m" if name.endswith(("_u", "_v", "_w")) else "rad", str(solid_file), "time_series")
                for tt, vv in zip(t, val): add_row(rows, run, "structure", name, vv, "m" if name.endswith(("_u", "_v", "_w")) else "rad", str(solid_file), "ok", tt)
            if state.ndim == 3 and state.shape[-1] >= 3:
                aoa_histories = structural_aoa_by_span(coords, state)
                aoa_plot_series = {}
                for station, values in aoa_histories.items():
                    aoa = values["aoa_deg"]
                    pitch = values["pitch_deg"]
                    metric = f"structural_aoa_{station}_deg"
                    add_row(rows, run, "structural_aoa", metric, np.nan, "deg", str(solid_file), "time_series; deformation contribution; +x reference flow")
                    for tt, vv in zip(t, aoa):
                        add_row(rows, run, "structural_aoa", metric, vv, "deg", str(solid_file), "simulation_sample; deformation contribution; +x reference flow", tt)
                    for tt, vv in zip(t, pitch):
                        add_row(rows, run, "structural_aoa", f"section_chord_pitch_{station}_deg", vv, "deg", str(solid_file), "simulation_sample", tt)
                    add_row(rows, run, "structural_aoa_summary", f"{metric}_max_abs", np.nanmax(np.abs(aoa)), "deg", str(solid_file), "maximum absolute over run")
                    add_row(rows, run, "structural_aoa_summary", f"{metric}_max", np.nanmax(aoa), "deg", str(solid_file), "maximum over run", float(t[np.nanargmax(aoa)]))
                    add_row(rows, run, "structural_aoa_summary", f"{metric}_min", np.nanmin(aoa), "deg", str(solid_file), "minimum over run", float(t[np.nanargmin(aoa)]))
                    aoa_plot_series[station.replace("_", " ")] = aoa
                plot_line(plots / "structural_aoa_vs_time.png", t, aoa_plot_series,
                          "Deformation-induced structural AoA at span stations", "AoA contribution (deg)")
            tip = signals.get("tip_w")
            if tip is not None:
                vel = finite_derivative(tip, t)
                for tt, vv in zip(t, vel): add_row(rows, run, "structure", "tip_w_velocity", vv, "m/s", str(solid_file), "derived_time_derivative", tt)
                plot_line(plots / "structure_response.png", t,
                          {k: v for k, v in signals.items() if k in ("tip_u", "tip_v", "tip_w", "mid_w", "leading_edge_w")},
                          "Structural displacement", "Displacement (m)")
                fig, ax = plt.subplots(figsize=(5, 5)); ax.plot(tip[cut:], vel[cut:], lw=.7); ax.set(xlabel="Tip w (m)", ylabel="Tip velocity (m/s)", title="Tip phase portrait"); ax.grid(True, alpha=.25); fig.tight_layout(); fig.savefig(plots / "phase_portrait.png", dpi=150); plt.close(fig)
                f, p, peak, _ = psd_metrics(tip[cut:], np.median(np.diff(t)))
                if len(f):
                    fig, ax = plt.subplots(figsize=(8, 4)); ax.semilogy(f, np.maximum(p, 1e-30)); ax.set(xlabel="Frequency (Hz)", ylabel="PSD (m²/Hz)", title="Tip displacement PSD"); ax.grid(True, alpha=.25); fig.tight_layout(); fig.savefig(plots / "tip_psd.png", dpi=150); plt.close(fig)
                    for ff, pp in zip(f, p): add_row(rows, run, "spectrum", "tip_w_psd", pp, "m²/Hz", str(solid_file), "welch", frequency=ff)
                env, bt, bv = bursts(tip[cut:], ti)
                plot_line(plots / "tip_envelope.png", ti, {"Hilbert amplitude": env}, "Tip displacement amplitude envelope", "Amplitude (m)")
                for tt, vv in zip(ti, env): add_row(rows, run, "structure_nonlinear", "tip_hilbert_envelope", vv, "m", str(solid_file), "hilbert", tt)
                burst_mask = env > (np.nanmean(env) + 2.5 * np.nanstd(env))
                padded = np.r_[False, burst_mask, False].astype(int)
                changes = np.diff(padded)
                burst_starts, burst_ends = np.where(changes == 1)[0], np.where(changes == -1)[0]
                durations = (burst_ends - burst_starts) * np.median(np.diff(ti)) if len(ti) > 1 else np.array([])
                for start_ix, end_ix, duration in zip(burst_starts, burst_ends, durations):
                    add_row(rows, run, "intermittency", "tip_burst_duration", duration, "s", str(solid_file), "envelope_threshold_2_5sigma", ti[start_ix])
                if len(durations):
                    fig, ax = plt.subplots(figsize=(6, 4)); ax.hist(durations, bins="auto"); ax.set(xlabel="Burst duration (s)", ylabel="Count", title="Tip envelope burst-duration distribution"); ax.grid(True, alpha=.25); fig.tight_layout(); fig.savefig(plots / "burst_duration_histogram.png", dpi=150); plt.close(fig)
                period = 1 / freq_gust if np.isfinite(freq_gust) and freq_gust > 0 else np.nan
                poincare_t = np.arange(ti[0] + period, ti[-1], period) if len(ti) and np.isfinite(period) else []
                poincare = np.interp(poincare_t, t, tip) if len(poincare_t) else np.array([])
                if len(poincare_t):
                    fig, ax = plt.subplots(figsize=(6, 4)); ax.plot(poincare_t, poincare, "."); ax.set(xlabel="Time (s)", ylabel="Tip w (m)", title=f"Poincaré samples ({freq_gust:g} Hz gust)"); ax.grid(True, alpha=.25); fig.tight_layout(); fig.savefig(plots / "poincare.png", dpi=150); plt.close(fig)
                for tt, vv in zip(poincare_t, poincare): add_row(rows, run, "structure_nonlinear", "poincare_tip_w", vv, "m", str(solid_file), "gust_period_sample", tt)
                det, lam, rr = recurrence_metrics(tip[cut:])
                metrics = [("dominant_frequency", peak, "Hz"), ("tip_rms", np.sqrt(np.mean((tip[cut:] - np.mean(tip[cut:])) ** 2)), "m"),
                           ("tip_peak_to_peak", np.ptp(tip[cut:]), "m"), ("rqa_determinism", det, "fraction"),
                           ("rqa_laminar_fraction", lam, "fraction"), ("recurrence_rate", rr, "fraction"),
                           ("zero_one_K", zero_one_test(tip[cut:]), "dimensionless"),
                           ("largest_lyapunov_rosenstein", lyapunov_rosenstein(tip[cut:], np.median(np.diff(t))), "1/s"),
                           ("burst_count", len(bt), "count"), ("poincare_sample_count", len(poincare), "count")]
                for name, val, unit in metrics: add_row(rows, run, "structure_nonlinear", name, val, unit, str(solid_file), "diagnostic_estimate")
                for tt, vv in zip(bt, bv): add_row(rows, run, "structure_nonlinear", "tip_envelope_burst_peak", vv, "m", str(solid_file), "ok", tt)
                if len(ti) > 100:
                    win = max(32, len(ti) // 4)
                    for wi, start in enumerate(range(0, len(ti) - win + 1, win)):
                        _, _, fp, _ = psd_metrics(tip[cut + start:cut + start + win], np.median(np.diff(t)))
                        add_row(rows, run, "stationarity", f"window_{wi}_dominant_frequency", fp, "Hz", str(solid_file), "windowed_spectrum")
            struct = (t, signals, nodes, state, coords)
        except Exception as exc:
            add_row(rows, run, "structure", "load_error", np.nan, "", str(solid_file), f"error: {exc}")
    else:
        add_row(rows, run, "structure", "structural_timeseries", np.nan, "", "", "missing_elastodynamics_xdmf")

    # Coupling CSV: force coefficients, transfer residuals, and actual stage times.
    coupling_csv = next(iter(run_dir.rglob("coupling_history.csv")), None)
    cdf = None
    if coupling_csv:
        try:
            cdf = pd.read_csv(coupling_csv)
            cdf["_t"] = coupling_time(cdf, coupling_csv)
            skip_cols = ("step", "time", "fluid_time_s", "solid_interval_end_s", "_t")
            for col in cdf.columns:
                if col in skip_cols or not pd.api.types.is_numeric_dtype(cdf[col]): continue
                unit = ("s" if col.endswith("_time") or col.endswith("_s") else "J" if col.endswith("_J") else
                        "dimensionless" if col.lower() in ("cl", "cd", "cm", "force_relative_increment", "force_relative_error", "geometry_relative_error") else "")
                for _, r in cdf[["_t", col]].iterrows():
                    add_row(rows, run, "coupling", col, r[col], unit, str(coupling_csv), "ok", r["_t"])
            for col in cdf.columns:
                if col in skip_cols or not pd.api.types.is_numeric_dtype(cdf[col]): continue
                add_row(rows, run, "coupling_summary", f"{col}_mean", cdf[col].mean(), "", str(coupling_csv))
                add_row(rows, run, "coupling_summary", f"{col}_max_abs", cdf[col].abs().max(), "", str(coupling_csv))
            if "_t" in cdf:
                for col in ["lift", "drag", "cl", "cd", "cm", "sample_fz"]:
                    if col in cdf:
                        plot_line(plots / f"{col}_history.png", cdf["_t"], {col: cdf[col]}, f"{col} history", col)
                        if len(cdf) >= 8:
                            load_env = np.abs(signal.hilbert(cdf[col].to_numpy(float) - cdf[col].mean()))
                            env_threshold = np.nanmean(load_env) + 2.5 * np.nanstd(load_env)
                            peak_ix, _ = signal.find_peaks(load_env, height=env_threshold)
                            plot_line(plots / f"{col}_envelope.png", cdf["_t"], {"Hilbert amplitude": load_env}, f"{col} amplitude envelope", col)
                            for tt, vv in zip(cdf["_t"], load_env): add_row(rows, run, "load_envelope", f"{col}_hilbert_envelope", vv, col, str(coupling_csv), "hilbert", tt)
                            for ix in peak_ix: add_row(rows, run, "load_bursts", f"{col}_burst_peak", load_env[ix], col, str(coupling_csv), "threshold_2_5sigma", cdf["_t"].iloc[ix])
                        _, _, peak, _ = psd_metrics(cdf[col].to_numpy(), np.median(np.diff(cdf["_t"])))
                        add_row(rows, run, "loads", f"{col}_dominant_frequency", peak, "Hz", str(coupling_csv), "diagnostic_estimate")
                        ff, pp, _, _ = psd_metrics(cdf[col].to_numpy(), np.median(np.diff(cdf["_t"])))
                        # Recompute the spectral density itself for output rows.
                        if len(ff):
                            freq, power = signal.welch(cdf[col].to_numpy(float) - cdf[col].mean(), fs=1 / np.median(np.diff(cdf["_t"])), nperseg=min(4096, len(cdf)))
                            for fbin, pbin in zip(freq, power): add_row(rows, run, "spectrum", f"{col}_psd", pbin, f"{col}²/Hz", str(coupling_csv), "welch", frequency=fbin)
                if struct and "tip_w" in struct[1]:
                    st, ss = struct[0], struct[1]
                    # Loads are at fluid_time_s, the time of the geometry they were computed on,
                    # so tip w is interpolated at the same instants (AUDIT F31).
                    tip_all = np.interp(cdf["_t"], st, ss["tip_w"])
                    cut_c = int(len(cdf) * transient)
                    tip = tip_all[cut_c:]
                    t_load = cdf["_t"].to_numpy(float)[cut_c:]
                    dt_load = np.median(np.diff(t_load)) if len(t_load) > 1 else np.nan
                    for col in ("lift", "sample_fz"):
                        if col not in cdf: continue
                        force = cdf[col].to_numpy(float)[cut_c:]
                        fig, ax = plt.subplots(figsize=(5, 4)); ax.plot(tip, force, lw=.7); ax.set(xlabel="Tip w (m)", ylabel=col, title=f"Force-displacement loop: {col} (after transient cut)"); ax.grid(True, alpha=.25); fig.tight_layout(); fig.savefig(plots / f"{col}_lissajous.png", dpi=150); plt.close(fig)
                        work = np.trapz(force, tip)
                        add_row(rows, run, "loads", f"{col}_displacement_loop_integral", work,
                                "J (total force x tip deflection; not the interface work - see interface_energy_history.csv)",
                                str(coupling_csv), "signed_loop_integral_after_transient_cut")
                        # Phase from the cross spectrum csd(tip, force) = conj(TIP) * FORCE:
                        # angle = phase(force) - phase(tip), positive means the force LEADS the tip.
                        if len(force) > 16:
                            freq, csd = signal.csd(tip - np.mean(tip), force - np.mean(force), fs=1 / dt_load, nperseg=min(1024, len(force)))
                            coherence_f, coh = signal.coherence(tip, force, fs=1 / dt_load, nperseg=min(1024, len(force)))
                            for fbin, value in zip(freq, csd):
                                add_row(rows, run, "cross_spectrum", f"tip_w_{col}_cross_spectrum_real", np.real(value), "mixed/Hz", str(coupling_csv), "csd", frequency=fbin)
                                add_row(rows, run, "cross_spectrum", f"tip_w_{col}_cross_spectrum_imag", np.imag(value), "mixed/Hz", str(coupling_csv), "csd", frequency=fbin)
                            for fbin, value in zip(coherence_f, coh): add_row(rows, run, "cross_spectrum", f"tip_w_{col}_coherence", value, "fraction", str(coupling_csv), "welch_coherence", frequency=fbin)
                            if len(csd) > 1:
                                band = np.argmax(np.abs(csd[1:])) + 1
                                phase = float(np.angle(csd[band]))
                                add_row(rows, run, "loads", f"tip_w_{col}_phase_force_minus_tip", phase, "rad (positive = force leads tip)", str(coupling_csv), f"at_{freq[band]:g}_Hz")
                        # Work per gust cycle, computed on phase-aligned cycle intervals.
                        period = 1 / freq_gust if np.isfinite(freq_gust) and freq_gust > 0 else np.nan
                        if np.isfinite(period) and len(t_load):
                            starts = np.arange(t_load[0], t_load[-1] - period, period)
                            for cycle_no, start in enumerate(starts):
                                mask = (t_load >= start) & (t_load < start + period)
                                if mask.sum() >= 3:
                                    cycle_work = np.trapz(force[mask], tip[mask])
                                    add_row(rows, run, "loads", f"{col}_work_per_gust_cycle", cycle_work, "J (total force x tip deflection)", str(coupling_csv), f"cycle_{cycle_no}", start)
        except Exception as exc:
            add_row(rows, run, "coupling", "csv_load_error", np.nan, "", str(coupling_csv), f"error: {exc}")
    else:
        add_row(rows, run, "coupling", "coupling_history", np.nan, "", "", "missing")

    station_csv = next(iter(run_dir.rglob("*_aerodynamic_station_history.csv")), None)
    if station_csv:
        try:
            adf = pd.read_csv(station_csv)
            coefficient_names = ("cl_section", "cd_section", "cm_section")
            for col in adf.columns:
                if col in ("step", "time_s", "station", "structural_aoa_deg", "section_chord_pitch_deg") or not pd.api.types.is_numeric_dtype(adf[col]):
                    continue
                unit = ("deg" if col.endswith("_deg") else "m" if col.endswith("_m") else
                        "m²/s" if "circulation" in col else "N" if col.endswith("_N") else
                        "N m" if col.endswith("_Nm") else "")
                for _, r in adf[["time_s", "station", col]].iterrows():
                    add_row(rows, run, "aerodynamic_station", f"station_{int(r['station'])}_{col}", r[col], unit, str(station_csv), "simulation_sample", r["time_s"])
            for coef in coefficient_names:
                if coef not in adf: continue
                fig, ax = plt.subplots(figsize=(9, 4.5))
                for station in sorted(adf.station.unique())[::max(1, len(adf.station.unique()) // 6)]:
                    part = adf[adf.station == station]
                    ax.plot(part.time_s, part[coef], lw=.8, label=f"station {int(station)}")
                ax.set(xlabel="Time (s)", ylabel=coef, title=f"Sectional {coef} histories"); ax.grid(True, alpha=.25); ax.legend(ncol=2); fig.tight_layout(); fig.savefig(plots / f"{coef}_stations.png", dpi=150); plt.close(fig)
                for station, part in adf.groupby("station"):
                    if len(part) < 8: continue
                    freq, power, peak, _ = psd_metrics(part[coef].to_numpy(), np.median(np.diff(part.time_s)))
                    add_row(rows, run, "aerodynamic_station_spectrum", f"station_{int(station)}_{coef}_dominant_frequency", peak, "Hz", str(station_csv), "diagnostic_estimate")
                    for fb, pb in zip(freq, power): add_row(rows, run, "spectrum", f"station_{int(station)}_{coef}_psd", pb, f"{coef}²/Hz", str(station_csv), "welch", frequency=fb)
            if "structural_aoa_deg" in adf:
                station_ids = np.array(sorted(adf.station.unique()), dtype=int)
                pick_ix = np.unique(np.rint(np.linspace(0, len(station_ids) - 1, 4)).astype(int))
                selected_stations = station_ids[pick_ix]
                aoa_series = {}
                for station in selected_stations:
                    part = adf[adf.station == station].sort_values("time_s")
                    label = f"station_{int(station)}"
                    aoa_series[label] = part.structural_aoa_deg.to_numpy(float)
                    metric = f"structural_aoa_station_{int(station)}_deg"
                    for tt, vv in zip(part.time_s, part.structural_aoa_deg):
                        add_row(rows, run, "structural_aoa", metric, vv, "deg", str(station_csv),
                                "simulation_sample; deformed LE/TE; +x reference flow", tt)
                    values = part.structural_aoa_deg.to_numpy(float)
                    if len(values):
                        imax, imin = int(np.nanargmax(values)), int(np.nanargmin(values))
                        add_row(rows, run, "structural_aoa_summary", f"{metric}_max_abs",
                                np.nanmax(np.abs(values)), "deg", str(station_csv), "maximum absolute over run")
                        add_row(rows, run, "structural_aoa_summary", f"{metric}_max",
                                values[imax], "deg", str(station_csv), "maximum over run", float(part.time_s.iloc[imax]))
                        add_row(rows, run, "structural_aoa_summary", f"{metric}_min",
                                values[imin], "deg", str(station_csv), "minimum over run", float(part.time_s.iloc[imin]))
                if aoa_series:
                    # All selected series share the fluid solver's station times.
                    common_times = adf[adf.station == selected_stations[0]].sort_values("time_s").time_s
                    plot_line(plots / "structural_aoa_aerodynamic_stations_vs_time.png", common_times,
                              aoa_series, "Deformation-induced AoA at uniform span stations", "AoA contribution (deg)")
        except Exception as exc:
            add_row(rows, run, "aerodynamic_station", "station_history_read_error", np.nan, "", str(station_csv), f"error: {exc}")

    # Direct simulation-time structural samples (state, velocity, acceleration,
    # strain/stress extrema, energy, and Newton convergence diagnostics).
    state_csv = next(iter(run_dir.rglob("solid_state_history.csv")), None)
    if state_csv:
        try:
            sdf = pd.read_csv(state_csv)
            for col in sdf.columns:
                if col in ("step", "time_s") or not pd.api.types.is_numeric_dtype(sdf[col]):
                    continue
                rotational = "theta_" in col
                unit = ("J" if col.endswith("_J") else "N/m" if "stress" in col else
                        ("rad" if rotational else "m") if "_displacement" in col else
                        ("rad/s" if rotational else "m/s") if "_velocity" in col else
                        ("rad/s²" if rotational else "m/s²") if "_acceleration" in col else "")
                cat = "solid_nonlinear_solver" if col.startswith("newton_") else "solid_energy" if col.startswith("E_") else "structure_state"
                for _, r in sdf[["time_s", col]].iterrows():
                    add_row(rows, run, cat, col, r[col], unit, str(state_csv), "simulation_sample", r["time_s"])
            for metric in ("newton_iterations", "newton_residual_norm", "newton_relative_residual", "membrane_stress_max_N_per_m", "surface_strain_max"):
                if metric in sdf:
                    plot_line(plots / f"{metric}.png", sdf.time_s, {metric: sdf[metric]}, metric.replace("_", " "), metric)
            if "E_total_J" in sdf and len(sdf):
                drift = float(sdf.E_total_J.iloc[-1] - sdf.E_total_J.iloc[0])
                add_row(rows, run, "solid_energy", "total_energy_drift", drift, "J", str(state_csv), "last_minus_first")
                add_row(rows, run, "solid_energy", "total_energy_relative_drift", drift / max(abs(float(sdf.E_total_J.iloc[0])), 1.0e-30), "fraction", str(state_csv), "last_minus_first_over_initial")
            disp_cols = [c for c in ("tip_u_displacement", "tip_v_displacement", "tip_w_displacement",
                                      "midspan_w_displacement", "leading_edge_midspan_w_displacement") if c in sdf]
            if disp_cols:
                plot_line(plots / "structural_displacements_simulation_csv.png", sdf.time_s,
                          {c.replace("_displacement", ""): sdf[c] for c in disp_cols},
                          "Structural displacement histories (simulation samples)", "Displacement (m)")
            if "tip_w_displacement" in sdf and "tip_w_velocity" in sdf:
                cut_state = int(len(sdf) * transient)
                fig, ax = plt.subplots(figsize=(5, 5)); ax.plot(sdf.tip_w_displacement.iloc[cut_state:], sdf.tip_w_velocity.iloc[cut_state:], lw=.7)
                ax.set(xlabel="Tip w (m)", ylabel="Tip velocity (m/s)", title="Tip phase portrait (solver velocity)"); ax.grid(True, alpha=.25)
                fig.tight_layout(); fig.savefig(plots / "phase_portrait_solver_velocity.png", dpi=150); plt.close(fig)
        except Exception as exc:
            add_row(rows, run, "structure", "state_history_read_error", np.nan, "", str(state_csv), f"error: {exc}")
    else:
        add_row(rows, run, "structure", "solid_state_history", np.nan, "", "", "missing")

    probe_csv = next(iter(run_dir.rglob("*_wake_probe_history.csv")), None)
    if probe_csv:
        try:
            pdf = pd.read_csv(probe_csv)
            for col in pdf.columns:
                if col in ("step", "time_s") or not pd.api.types.is_numeric_dtype(pdf[col]):
                    continue
                unit = "m/s" if col.endswith("_m_s") else "m" if col.endswith("_m") else ""
                for _, r in pdf[["time_s", col]].iterrows():
                    add_row(rows, run, "flow_probe", col, r[col], unit, str(probe_csv), "fixed_spatial_probe", r["time_s"])
                if col.endswith("_speed_m_s"):
                    f, p, peak, _ = psd_metrics(pdf[col].to_numpy(), np.median(np.diff(pdf.time_s))) if len(pdf) > 1 else ([], [], np.nan, np.nan)
                    add_row(rows, run, "flow_probe", col + "_dominant_frequency", peak, "Hz", str(probe_csv), "diagnostic_estimate")
                    if np.isfinite(peak):
                        chord = info["c_ref"]   # from this run's saved config, not the live repo config
                        vref = info["vinf"]
                        st = peak * chord / vref if np.isfinite(chord) and np.isfinite(vref) and vref != 0 else np.nan
                        add_row(rows, run, "flow_probe", col + "_strouhal", st, "dimensionless", str(probe_csv), "fD_over_V")
                    if len(f):
                        for fb, pb in zip(f, p): add_row(rows, run, "spectrum", col + "_psd", pb, "(m/s)²/Hz", str(probe_csv), "welch", frequency=fb)
                    values = pdf[col].to_numpy(float)
                    values = values[np.isfinite(values)]
                    if len(values) > 2:
                        values = values - np.mean(values)
                        corr = signal.correlate(values, values, mode="full", method="fft")[len(values)-1:]
                        corr = corr / max(corr[0], 1e-30)
                        lag_dt = float(np.median(np.diff(pdf.time_s)))
                        max_lag = min(len(corr), max(2, int(2.0 / lag_dt)))
                        for lag, value in enumerate(corr[:max_lag]):
                            add_row(rows, run, "flow_probe_autocorrelation", col, value, "fraction", str(probe_csv), "normalized", lag * lag_dt)
                    plot_line(plots / f"{col}.png", pdf.time_s, {col: pdf[col]}, col.replace("_", " "), "m/s")
        except Exception as exc:
            add_row(rows, run, "flow_probe", "probe_history_read_error", np.nan, "", str(probe_csv), f"error: {exc}")

    # Per-span force arrays in JSONL, when available. These are dimensional forces.
    force_jsonl = next(iter(run_dir.rglob("forces_sent_received_history.jsonl")), None)
    if force_jsonl:
        try:
            recs = []
            with force_jsonl.open() as fh:
                for line in fh:
                    try: recs.append(json.loads(line))
                    except json.JSONDecodeError: continue
            dt_run = info["dt"]
            tt = np.array([r["fluid_time_s"] if r.get("fluid_time_s") is not None
                           else (r.get("step", np.nan) - 1) * dt_run for r in recs], dtype=float)
            for key in ("force_received", "force_sent"):
                if not any(key in r for r in recs): continue
                arrays = [np.asarray(r.get(key, []), float) for r in recs]
                if not arrays or not arrays[0].ndim == 2: continue
                length = min(map(len, arrays)); arr = np.asarray([a[:length] for a in arrays])
                total = np.nansum(arr, axis=1)
                for comp, label in enumerate(("x", "y", "z")):
                    if comp >= total.shape[-1]: continue
                    plot_line(plots / f"{key}_{label}.png", tt, {f"total_{label}": total[:, comp]}, f"{key} total force {label}", "Force")
                    for tval, value in zip(tt, total[:, comp]): add_row(rows, run, "loads", f"{key}_total_{label}", value, "N", str(force_jsonl), "per_step_sum", tval)
                    add_row(rows, run, "loads_summary", f"{key}_total_{label}_rms", np.sqrt(np.nanmean(total[:, comp] ** 2)), "N", str(force_jsonl))
                # Span-station force histories (bounded number of rows and plot traces).
                for station in sorted(set([0, length // 4, length // 2, 3 * length // 4, length - 1])):
                    for comp, label in enumerate(("x", "y", "z")):
                        if comp >= arr.shape[-1]: continue
                        for tval, value in zip(tt, arr[:, station, comp]):
                            add_row(rows, run, "loads_station", f"{key}_station_{station}_{label}", value, "N", str(force_jsonl), "per_step", tval)
        except Exception as exc:
            add_row(rows, run, "loads", "force_jsonl_error", np.nan, "", str(force_jsonl), f"error: {exc}")

    # Particle fields: use saved particle velocity/vorticity/sigma/circulation.
    # The default stride limits I/O for large wake dumps; set --particle-stride 1 for all.
    particle_files = sorted(run_dir.rglob("*pfield.*.xmf"), key=lambda p: int(re.search(r"\.(\d+)\.xmf$", p.name).group(1)) if re.search(r"\.(\d+)\.xmf$", p.name) else -1)
    particle_files = [p for p in particle_files if "staticpfield" not in p.name.lower()]
    if particle_files:
        selected = particle_files[::args.particle_stride]
        sampled_times, enstrophy, circ, wake_lengths, probe_series = [], [], [], [], {"probe_1": [], "probe_2": [], "probe_3": []}
        for pf in selected:
            try:
                root = ET.parse(pf).getroot()
                items = {}
                for a in root.iter():
                    if a.tag.endswith("Attribute"):
                        di = next((n for n in a.iter() if n.tag.endswith("DataItem")), None)
                        if di is not None and di.text and ":" in di.text:
                            hname, ds = di.text.strip().split(":", 1); items[a.attrib.get("Name", "").lower()] = (pf.parent / hname, ds)
                geom = next(n for n in root.iter() if n.tag.endswith("Geometry"))
                di = next(n for n in geom.iter() if n.tag.endswith("DataItem")); hname, ds = di.text.strip().split(":", 1)
                with h5py.File(pf.parent / hname, "r") as h5:
                    xyz = h5[ds][...]
                    def read_field(aliases):
                        for alias in aliases:
                            if alias in items:
                                return h5[items[alias][1]][...]
                        return None
                    vort = read_field(["vorticity"])
                    gam = read_field(["gamma"])   # vector particle strength Gamma (m^3/s)
                    h5_time = float(np.asarray(h5["t"][...]).ravel()[0]) if "t" in h5 else np.nan
                    sig = read_field(["sigma"]); vel = read_field(["velocity"])
                    vol = read_field(["vol"])
                    grad_x = read_field(["velocity gradient x"])
                    grad_y = read_field(["velocity gradient y"])
                    grad_z = read_field(["velocity gradient z"])
                stepm = re.search(r"\.(\d+)\.xmf$", pf.name); step = int(stepm.group(1)) if stepm else len(sampled_times)
                # Snapshot time: FLOWVPM's stored time, else step * the run's dt (AUDIT F30).
                if np.isfinite(h5_time):
                    pt = h5_time
                elif np.isfinite(info["dt"]):
                    pt = step * info["dt"]
                else:
                    pt = step * args.dt
                    add_row(rows, run, "flow", "snapshot_time_source", np.nan, "", str(pf), f"fallback --dt={args.dt}")
                sampled_times.append(pt)
                if vort is not None:
                    omega2 = np.sum(vort * vort, axis=1)
                    weights = np.asarray(vol).reshape(-1) if vol is not None else np.ones(len(omega2))
                    enstrophy.append(0.5 * float(np.nansum(omega2 * weights)))
                else: enstrophy.append(np.nan)
                # Total circulation is the norm of the vector sum of the particle strengths; a sum of
                # per-particle scalars grows with the particle count (AUDIT F65).
                if gam is not None and np.ndim(gam) == 2 and np.shape(gam)[1] == 3:
                    circ.append(float(np.linalg.norm(np.nansum(gam, axis=0))))
                else: circ.append(np.nan)
                wake_lengths.append(float(np.ptp(xyz[:, 0])) if len(xyz) else np.nan)
                qvals = None
                if grad_x is not None and grad_y is not None and grad_z is not None:
                    # Gradient vectors are the x/y/z derivative columns of velocity.
                    grad = np.stack((grad_x, grad_y, grad_z), axis=-1)
                    strain = 0.5 * (grad + np.swapaxes(grad, 1, 2))
                    rotation = 0.5 * (grad - np.swapaxes(grad, 1, 2))
                    qvals = 0.5 * (np.sum(rotation * rotation, axis=(1, 2)) - np.sum(strain * strain, axis=(1, 2)))
                    add_row(rows, run, "flow", "q_criterion_max", np.nanmax(qvals), "1/s²", str(pf), "particle_field_snapshot", pt)
                    add_row(rows, run, "flow", "q_criterion_mean", np.nanmean(qvals), "1/s²", str(pf), "particle_field_snapshot", pt)
                if vort is not None:
                    add_row(rows, run, "flow", "vorticity_magnitude_max", np.nanmax(np.sqrt(np.sum(vort * vort, axis=1))), "1/s", str(pf), "particle_field_snapshot", pt)
                # Probe values via 5 nearest particle velocities; existing XDMF field velocity.
                if vel is not None and len(xyz):
                    for key, target in zip(probe_series, ((1.05, 0, 0), (1.25, 0, 0), (1.5, 0, 0))):
                        # Only particles within 2 core radii count; otherwise the "probe" can report
                        # far-away particles (AUDIT F67).
                        radius = 2.0 * float(np.nanmedian(sig)) if sig is not None and len(sig) else np.inf
                        k = min(5, len(xyz)); dist, inds = cKDTree(xyz).query(target, k=k, distance_upper_bound=radius)
                        dist, inds = np.atleast_1d(dist), np.atleast_1d(inds)
                        valid = inds[np.isfinite(dist)]
                        probe_series[key].append(float(np.nanmean(np.linalg.norm(vel[valid], axis=-1))) if len(valid) else np.nan)
                    for key in probe_series:
                        if len(probe_series[key]) < len(sampled_times): probe_series[key].append(np.nan)
                else:
                    for key in probe_series: probe_series[key].append(np.nan)
            except Exception as exc:
                add_row(rows, run, "flow", "particle_snapshot_error", np.nan, "", str(pf), f"error: {exc}")
        for met, vals, unit in (("particle_enstrophy_proxy", enstrophy, "vorticity² sum"), ("total_particle_circulation", circ, "m³/s (|sum of vector Gamma|)"), ("wake_length_x", wake_lengths, "m")):
            for tt, val in zip(sampled_times, vals): add_row(rows, run, "flow", met, val, unit, "particle XMF/HDF", "sampled_snapshot", tt)
            if len(vals) and np.any(np.isfinite(vals)): plot_line(plots / f"{met}.png", sampled_times, {met: vals}, met.replace("_", " "), unit)
        for key, vals in probe_series.items():
            for tt, val in zip(sampled_times, vals): add_row(rows, run, "flow_probe", key + "_speed_nearest_particles", val, "m/s", "particle velocity; nearest <=5 particles within 2 sigma", "proxy_not_fixed_spatial_probe", tt)
            if len(vals) and np.any(np.isfinite(vals)):
                plot_line(plots / f"{key}.png", sampled_times, {key: vals}, f"{key} nearest-particle speed proxy", "m/s")
    else:
        add_row(rows, run, "flow", "particle_snapshots", np.nan, "", "", "missing")

    # Optional requested quantities that require outputs absent from many runs.
    stress = next(iter(run_dir.rglob("membrane_stress.pvd")), None)
    solid_diag = next(iter(run_dir.rglob("solid_v18_diagnostics.csv")), None)
    for name, file in (("membrane_stress", stress), ("solid_newton_diagnostics", solid_diag)):
        add_row(rows, run, "availability", name, 1 if file else np.nan, "present", str(file) if file else "", "available" if file else "missing_from_run")
    if solid_diag:
        try:
            sdf = pd.read_csv(solid_diag)
            for col in sdf.select_dtypes(include=[np.number]):
                add_row(rows, run, "solid_diagnostics", f"{col}_mean", sdf[col].mean(), "", str(solid_diag))
                add_row(rows, run, "solid_diagnostics", f"{col}_max", sdf[col].max(), "", str(solid_diag))
        except Exception as exc: add_row(rows, run, "solid_diagnostics", "read_error", np.nan, "", str(solid_diag), f"error: {exc}")

    # Run parameter metadata for sweep comparisons.
    run_config_dir = next((p for p in (run_dir / "config", run_dir / "results" / "config") if p.is_dir()), None)
    config_sources = ([run_config_dir / "fluid_params.yaml", run_config_dir / "coupling_params.yaml"]
                      if run_config_dir else [])
    config_status = "saved_run_config" if run_config_dir else "missing_saved_run_config"
    add_row(rows, run, "run_metadata", "saved_config_available", 1 if run_config_dir else 0,
            "boolean", str(run_config_dir) if run_config_dir else "", config_status)
    for metric, value, unit in (("vinf", info["vinf"], "m/s"), ("gust_frequency", info["gust_frequency_hz"], "Hz"),
                                ("gust_amplitude", info["gust_amplitude_m_s"], "m/s (|freestream_oscillation|)")):
        add_row(rows, run, "run_metadata", metric, value, unit,
                str(run_config_dir) if run_config_dir else "", "sweep_parameter" if run_config_dir else "missing_saved_run_config")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("/media/dysco/New Volume/Neeraj/VarFlExI_Results/rect_nonlinear"), help="single run directory")
    parser.add_argument("--output", type=Path, default=None, help="output CSV (default: each run's coupling/nonlinear_analysis.csv)")
    parser.add_argument("--transient-fraction", type=float, default=.4, help="discard this fraction for nonlinear summary metrics")
    parser.add_argument("--gust-frequency", type=float, default=None,
                        help="override the forcing frequency (Hz) for Poincare sampling; default: the run's freestream_frequency_hz")
    parser.add_argument("--dt", type=float, default=.001,
                        help="last-resort particle snapshot dt (s), used only when neither h5['t'] nor the run config is available")
    parser.add_argument("--particle-stride", type=int, default=10, help="analyze every Nth particle snapshot; 1 reads all")
    parser.add_argument("--sweep-root", type=Path, default=None, help="analyze each child run directory for bifurcation plots")
    args = parser.parse_args()
    if not 0 <= args.transient_fraction < 1: parser.error("--transient-fraction must be in [0,1)")
    if args.particle_stride < 1: parser.error("--particle-stride must be >= 1")
    runs = sorted([p for p in args.sweep_root.iterdir() if p.is_dir()]) if args.sweep_root else [args.run_dir]
    if not runs:
        parser.error("No run directories found")
    all_rows = []
    for run in runs:
        if not run.exists():
            print(f"warning: run directory not found: {run}", file=sys.stderr)
            add_row(all_rows, run.name, "run", "run_directory", np.nan, "", str(run), "missing")
            continue
        print(f"Analyzing {run}")
        analyze_run(run.resolve(), args, all_rows)
    df = pd.DataFrame(all_rows, columns=["run", "category", "metric", "time_s", "frequency_hz", "value", "units", "source", "status"])
    if args.output:
        target = args.output
        target.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(target, index=False)
        print(f"Wrote {target} ({len(df)} rows)")
    else:
        # One combined output for sweep mode; otherwise conventional coupling location.
        if args.sweep_root:
            target = args.sweep_root / "nonlinear_analysis.csv"
            target.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(target, index=False)
            print(f"Wrote {target} ({len(df)} rows)")
        else:
            target = runs[0] / "coupling" / "nonlinear_analysis.csv"
            target.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(target, index=False)
            print(f"Wrote {target} ({len(df)} rows)")
    if args.sweep_root:
        make_sweep_plot(df, args.sweep_root)


def make_sweep_plot(df, root):
    meta = df[(df.category == "run_metadata") & df.metric.isin(["vinf", "gust_amplitude", "gust_frequency"])].pivot_table(index="run", columns="metric", values="value", aggfunc="first")
    summaries = df[df.category.isin(["structure_nonlinear"]) & df.metric.isin(["tip_rms", "tip_peak_to_peak", "dominant_frequency", "largest_lyapunov_rosenstein", "rqa_laminar_fraction"])]
    if summaries.empty or meta.empty: return
    joined = summaries.merge(meta, left_on="run", right_index=True, how="left")
    # Use the metadata column that actually varies across runs (AUDIT F64).
    varying = [c for c in ("vinf", "gust_amplitude", "gust_frequency") if c in joined and joined[c].nunique(dropna=True) > 1]
    if not varying:
        print("sweep plot skipped: no run-metadata column (vinf, gust_amplitude, gust_frequency) varies across runs")
        return
    xcol = varying[0]
    fig, axes = plt.subplots(3, 2, figsize=(10, 10)); axes = axes.ravel()
    for ax, metric in zip(axes, ["tip_rms", "tip_peak_to_peak", "dominant_frequency", "largest_lyapunov_rosenstein", "rqa_laminar_fraction"]):
        d = joined[joined.metric == metric].sort_values(xcol)
        ax.plot(d[xcol], d.value, "o-"); ax.set(xlabel=xcol, ylabel=metric); ax.grid(True, alpha=.25)
    axes[-1].axis("off"); fig.suptitle("Bifurcation / run sweep summary (one point per run)"); fig.tight_layout(); fig.savefig(root / "nonlinear_bifurcation_sweep.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()

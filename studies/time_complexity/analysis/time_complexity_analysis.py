# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # VarFlExI time complexity (paper Sec. 4.2 / 5.1, Table 6)
#
# Reads `results/<set>/benchmark_runs.csv` (one row per repeat, written by
# `benchmark.py`) and the per-step `coupling_history.csv` / `memory_samples.csv`
# of every run, and writes vector-PDF figures to `figures/` and LaTeX tables to
# `tables/`.
#
# **Timing model.** One coupled step = disjoint components that sum to the
# coupler step wall time: `fluid_advance` (FLOWUnsteady step between callbacks:
# geometry hook, VLM solve, shedding, rVPM/FMM advance), `fluid_callback`
# (force extraction), `solid_solve` (Newton), `force_transfer`,
# `geometry_transfer`, `solid_io`, `solid_post` and `coupler_other` (socket
# exchange and coupler processing). Warm-up steps (Julia JIT) and the last step
# are excluded; start-up (process launch to the first coupled step) is reported
# separately.
#
# **Fits.** Exponents are least-squares slopes of log(cost) on log(size) over
# all repeats; the 95 % interval is the t-interval of the slope. They describe
# the sampled range only, not an asymptotic statement. For the per-step fluid
# cost against the instantaneous particle count the steps are first binned in
# log N (medians), because consecutive steps are correlated.

# %%
from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

try:
    HERE = Path(__file__).resolve().parent
except NameError:  # notebook
    HERE = Path.cwd()
STUDY = HERE.parent if HERE.name == "analysis" else HERE
sys.path.insert(0, str(STUDY.parent / "common"))
import varflexi_post as vp  # noqa: E402

import matplotlib  # noqa: E402

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402

vp.set_style()
RESULTS = STUDY / "results"
FIG = STUDY / "figures"
TAB = STUDY / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

COMPONENTS = ["fluid_advance", "fluid_callback", "solid_solve", "force_transfer", "geometry_transfer",
              "solid_io", "solid_post", "coupler_other"]
LABELS = {
    "fluid_advance": "fluid advance (VLM + rVPM/FMM)",
    "fluid_callback": "force extraction",
    "solid_solve": "solid Newton solve",
    "force_transfer": "force transfer F$\\to$S",
    "geometry_transfer": "geometry transfer S$\\to$F",
    "solid_io": "solid output",
    "solid_post": "solid post-processing",
    "coupler_other": "coupler / sockets",
    "step": "total step",
}
COLORS = dict(zip(COMPONENTS + ["step"], vp.PALETTE + ["#999999", "#000000"]))
SIZE_AXES = {
    "n_span": ("$N_\\mathrm{span}$", ["fluid_advance", "fluid_callback", "force_transfer", "geometry_transfer", "step"]),
    "n_structural_dof": ("structural DOF", ["solid_solve", "force_transfer", "geometry_transfer", "solid_io",
                                            "solid_post", "step"]),
    "particles_per_step": ("particles shed per step $p$", ["fluid_advance", "fluid_callback", "step"]),
}
CONTEXT = ["n_span", "n_structural_dof", "particles_per_step", "dt"]
SET_ORDER = ["smoke", "paper_table6", "scaling_nspan", "scaling_solid_mesh", "scaling_pps", "particle_growth"]


def mean_col(c: str) -> str:
    return "mean_step_s" if c == "step" else f"mean_{c}_step_s"


# %% [markdown]
# ## Load the runs

# %%
def load_runs() -> pd.DataFrame:
    frames = []
    for path in sorted(RESULTS.glob("*/benchmark_runs.csv")):
        df = pd.read_csv(path)
        frames.append(df)
    if not frames:
        raise SystemExit(f"no benchmark_runs.csv under {RESULTS}; run benchmark.py first")
    runs = pd.concat(frames, ignore_index=True)
    order = {s: i for i, s in enumerate(SET_ORDER)}
    runs["_order"] = runs["set"].map(lambda s: order.get(s, 99))
    return runs.sort_values(["_order", "set", "case", "repeat"]).drop(columns="_order").reset_index(drop=True)


runs = load_runs()
print(runs.groupby("set").size().rename("runs").to_string())
high_load = runs[runs["loadavg_before_1min"] > 0.5 * runs["threads"].max() + 1.0]
if len(high_load):
    warnings.warn(f"{len(high_load)} run(s) started with 1-min load average > threads + 1 "
                  f"(max {runs['loadavg_before_1min'].max():.1f}): the machine was not idle")


def case_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Mean and 95 % t-interval over repeats, per case."""
    cols = [mean_col(c) for c in COMPONENTS + ["step"]] + ["m_peak_mib", "t_launch_to_first_step_s",
                                                           "t_warmup_steps_s", "n_particles_mean_measured",
                                                           "mean_newton_iterations"]
    out = []
    for (s, case), g in df.groupby(["set", "case"], sort=False):
        rec = {"set": s, "case": case, "n": len(g)}
        for c in CONTEXT + ["nx", "ny", "n_benchmark_steps"]:
            rec[c] = g[c].iloc[0]
        for c in cols:
            v = g[c].dropna().to_numpy(float)
            rec[c] = v.mean() if v.size else np.nan
            rec[c + "_ci"] = (stats.t.ppf(0.975, v.size - 1) * v.std(ddof=1) / math.sqrt(v.size)) if v.size > 1 else np.nan
        out.append(rec)
    return pd.DataFrame(out)


summary = case_summary(runs)
summary[["set", "case", "n", "n_span", "n_structural_dof", "particles_per_step", "dt", "mean_step_s",
         "mean_step_s_ci", "m_peak_mib"]]


# %% [markdown]
# ## Per-component cost per step (stacked bars)

# %%
def plot_components(set_name: str) -> Path | None:
    s = summary[summary["set"] == set_name]
    if s.empty:
        return None
    fig, ax = plt.subplots(figsize=(vp.DOUBLE_COLUMN if len(s) > 4 else vp.SINGLE_COLUMN, 2.6))
    x = np.arange(len(s))
    bottom = np.zeros(len(s))
    for c in COMPONENTS:
        v = s[mean_col(c)].fillna(0.0).clip(lower=0.0).to_numpy()
        ax.bar(x, v, bottom=bottom, width=0.7, color=COLORS[c], label=LABELS[c], edgecolor="white", linewidth=0.3)
        bottom += v
    ax.errorbar(x, s["mean_step_s"], yerr=s["mean_step_s_ci"], fmt="none", ecolor="k", capsize=2, lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", " ") for c in s["case"]], rotation=30, ha="right")
    ax.set_ylabel("wall time per coupled step [s]")
    ax.set_yscale("log" if s["mean_step_s"].max() / max(s["mean_step_s"].min(), 1e-9) > 30 else "linear")
    ax.legend(ncol=2, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title(f"{set_name}: mean over repeats (error bar: 95 % CI of the total)")
    return vp.save_diagnostic(fig, FIG / f"tc_components_{set_name}")


for set_name in summary["set"].unique():
    plot_components(set_name)


# %% [markdown]
# ## Scaling with problem size: fitted exponents

# %%
def subsets(df: pd.DataFrame):
    """(set, x column, rows) where only x varies among the size parameters."""
    for set_name, g in df.groupby("set", sort=False):
        for xcol in SIZE_AXES:
            others = [c for c in CONTEXT if c != xcol]
            ref = {c: g[c].mode().iloc[0] for c in others}
            sub = g[np.logical_and.reduce([np.isclose(g[c].astype(float), float(ref[c])) for c in others])]
            if sub[xcol].nunique() >= 2:
                yield set_name, xcol, sub


def power_fit(x, y) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    x, y = x[ok], y[ok]
    if np.unique(x).size < 2:
        return {}
    res = stats.linregress(np.log(x), np.log(y))
    n = x.size
    half = stats.t.ppf(0.975, n - 2) * res.stderr if n > 2 else np.nan
    return {"p": res.slope, "ci": half, "a": res.intercept, "r2": res.rvalue ** 2, "n": n,
            "x_min": x.min(), "x_max": x.max()}


fits = []
for set_name, xcol, sub in subsets(runs):
    label, comps = SIZE_AXES[xcol]
    fig, ax = plt.subplots(figsize=(vp.SINGLE_COLUMN, 2.6))
    for c in comps:
        col = mean_col(c)
        f = power_fit(sub[xcol], sub[col])
        g = sub.groupby(xcol)[col]
        m, sd, n = g.mean(), g.std(), g.count()
        ci = stats.t.ppf(0.975, np.maximum(n - 1, 1)) * sd / np.sqrt(n)
        if not f or (m <= 0).all():
            continue
        fits.append({"set": set_name, "x": xcol, "component": c, **f})
        ax.errorbar(m.index, m.values, yerr=ci.values, fmt=vp.MARKERS[comps.index(c) % 8], color=COLORS[c],
                    ms=3, capsize=1.5, lw=0.6, label=f"{LABELS[c]}: $p$ = {f['p']:.2f} $\\pm$ {f['ci']:.2f}"
                    if np.isfinite(f["ci"]) else f"{LABELS[c]}: $p$ = {f['p']:.2f}")
        xs = np.geomspace(f["x_min"], f["x_max"], 20)
        ax.plot(xs, np.exp(f["a"]) * xs ** f["p"], color=COLORS[c], lw=0.6, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(label)
    ax.set_ylabel("wall time per step [s]")
    ax.legend(fontsize=5.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title(f"{set_name}: exponent $\\pm$ 95 % CI", fontsize=7)
    vp.save_diagnostic(fig, FIG / f"tc_scaling_{set_name}_{xcol}")
    plt.close(fig)
fits = pd.DataFrame(fits)
fits


# %% [markdown]
# ## Per-step fluid cost against the instantaneous particle count
#
# Every post-warm-up step of every run is a point (N_p, cost). `particle_growth`
# spans the widest range; the other sets are overlaid. Reference lines
# c N log N and c N^2 pass through the median binned point.

# %%
def per_step(row: pd.Series) -> pd.DataFrame | None:
    path = Path(row["run_dir"]) / "results" / "coupling" / "coupling_history.csv"
    if not path.exists():
        return None
    d = pd.read_csv(path, usecols=["step", "particle_count", "fluid_advance_between_callbacks_time",
                                   "fluid_step_time", "coupler_step_wall_time"])
    d = d[(d["step"] > row["n_warm"]) & (d["step"] < d["step"].max())].dropna()
    d = d.rename(columns={"fluid_advance_between_callbacks_time": "fluid_advance", "fluid_step_time": "fluid_callback"})
    d["set"], d["case"], d["repeat"] = row["set"], row["case"], row["repeat"]
    d["n_span"], d["particles_per_step"] = row["n_span"], row["particles_per_step"]
    return d


steps = pd.concat([d for _, r in runs.iterrows() if (d := per_step(r)) is not None], ignore_index=True)


def binned(d: pd.DataFrame, ycol: str, nbins: int = 24, nmin: int = 3) -> pd.DataFrame:
    d = d[(d["particle_count"] > 0) & (d[ycol] > 0)]
    if d.empty:
        return d
    edges = np.geomspace(d["particle_count"].min(), d["particle_count"].max() * 1.0001, nbins + 1)
    d = d.assign(bin=np.digitize(d["particle_count"], edges))
    b = d.groupby("bin").agg(N=("particle_count", "median"), t=(ycol, "median"), k=(ycol, "size"))
    return b[b["k"] >= nmin]


def growth_fit(d: pd.DataFrame, ycol: str) -> dict:
    b = binned(d, ycol)
    out = {}
    if len(b) >= 3:
        # upper half of the log-N range: past the constant VLM/overhead floor
        upper = b[b["N"] >= np.sqrt(b["N"].min() * b["N"].max())]
        for tag, bb in (("all", b), ("upper", upper)):
            f = power_fit(bb["N"], bb["t"])
            out.update({f"{tag}_{k}": v for k, v in f.items()})
        try:
            popt, pcov = curve_fit(lambda n, c0, c, p: c0 + c * n ** p, b["N"], b["t"],
                                   p0=[b["t"].min() * 0.5, b["t"].max() / b["N"].max(), 1.0], maxfev=20000)
            out["floor_p"], out["floor_ci"] = popt[2], 1.96 * math.sqrt(max(pcov[2, 2], 0.0))
            out["floor_c0"] = popt[0]
        except (RuntimeError, ValueError):
            pass
    return out


growth_rows = []
src = steps[steps["set"] == "particle_growth"]
if src.empty:
    src = steps
    print("particle_growth not run: using the pooled per-step data of", sorted(steps["set"].unique()))
fig, axes = plt.subplots(1, 2, figsize=(vp.DOUBLE_COLUMN, 2.6))
for ax, ycol in zip(axes, ["fluid_advance", "fluid_callback"]):
    other = steps[~steps.index.isin(src.index)]
    if not other.empty:
        ax.scatter(other["particle_count"], other[ycol], s=1, color="#bbbbbb", lw=0, label="other sets", rasterized=True)
    ax.scatter(src["particle_count"], src[ycol], s=1, color=COLORS[ycol], lw=0, alpha=0.4, rasterized=True,
               label="per step")
    b = binned(src, ycol)
    f = growth_fit(src, ycol)
    growth_rows.append({"component": ycol, **f, "source": ",".join(sorted(src["set"].unique()))})
    if len(b):
        ax.plot(b["N"], b["t"], "o", color="k", ms=2.5, label="binned median")
        Nm, tm = b["N"].iloc[len(b) // 2], b["t"].iloc[len(b) // 2]
        Ns = np.geomspace(b["N"].min(), b["N"].max(), 50)
        ax.plot(Ns, tm * (Ns * np.log(Ns)) / (Nm * np.log(Nm)), "k--", lw=0.7, label="$N\\log N$")
        ax.plot(Ns, tm * (Ns / Nm) ** 2, "k:", lw=0.7, label="$N^2$")
        if "upper_p" in f:
            lab = f"fit (upper half): $p$ = {f['upper_p']:.2f}"
            lab += f" $\\pm$ {f['upper_ci']:.2f}" if np.isfinite(f.get("upper_ci", np.nan)) else ""
            ax.plot(Ns[Ns >= b['N'].min() ** 0.5 * b['N'].max() ** 0.5],
                    np.exp(f["upper_a"]) * Ns[Ns >= b['N'].min() ** 0.5 * b['N'].max() ** 0.5] ** f["upper_p"],
                    color=COLORS[ycol], lw=1.0, label=lab)
        ax.set_ylim(b["t"].min() / 3, b["t"].max() * 3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("particles $N_p$")
    ax.set_ylabel(f"{LABELS[ycol]} per step [s]")
    ax.legend(fontsize=5.5)
vp.save_diagnostic(fig, FIG / "tc_fluid_cost_vs_particles")
plt.close(fig)
growth = pd.DataFrame(growth_rows)
growth


# %% [markdown]
# ## Memory
#
# Peak proportional set size (PSS) of the whole process tree (coupler + solid +
# fluid), and the fluid (Julia) and Python shares. FLOWVPM preallocates the
# particle field for max(4e5, 3 x the estimated particle count), so the fluid
# memory reflects that capacity, not the instantaneous N_p.

# %%
def memory_peaks(row: pd.Series) -> dict:
    p = Path(row["run_dir"]) / "memory_samples.csv"
    if not p.exists():
        return {}
    m = pd.read_csv(p)
    return {"pss_julia_peak_mib": m["pss_julia_mib"].max(), "pss_python_peak_mib": m["pss_python_mib"].max()}


mem = pd.concat([runs, pd.DataFrame([memory_peaks(r) for _, r in runs.iterrows()])], axis=1)
fig, axes = plt.subplots(1, 3, figsize=(vp.DOUBLE_COLUMN, 2.3))
for ax, (xcol, (label, _)) in zip(axes, SIZE_AXES.items()):
    plotted = False
    for i, (set_name, x, sub) in enumerate([t for t in subsets(mem) if t[1] == xcol]):
        g = sub.groupby(xcol)
        for col, ls, lab in (("m_peak_mib", "-", "total"), ("pss_julia_peak_mib", "--", "fluid (Julia)"),
                             ("pss_python_peak_mib", ":", "solid + coupler (Python)")):
            if col in sub:
                mm = g[col].mean()
                ax.plot(mm.index, mm.values, ls, marker=vp.MARKERS[i % 8], color=vp.PALETTE[i % 8],
                        label=f"{set_name}: {lab}")
                plotted = True
    ax.set_xscale("log")
    ax.set_xlabel(label)
    ax.set_ylabel("peak PSS [MiB]")
    if plotted:
        ax.legend(fontsize=4.5)
vp.save_diagnostic(fig, FIG / "tc_memory")
plt.close(fig)

trace_runs = runs[runs["set"] == "particle_growth"]
if trace_runs.empty:
    trace_runs = runs.iloc[[runs["n_particles_final"].idxmax()]]
r0 = trace_runs.iloc[0]
m = pd.read_csv(Path(r0["run_dir"]) / "memory_samples.csv")
m = m[m["particle_count"].notna()]
if not m.empty:
    fig, ax = plt.subplots(figsize=(vp.SINGLE_COLUMN, 2.3))
    ax.plot(m["particle_count"], m["pss_mib"], label="total")
    ax.plot(m["particle_count"], m["pss_julia_mib"], "--", label="fluid (Julia)")
    ax.plot(m["particle_count"], m["pss_python_mib"], ":", label="solid + coupler")
    ax.set_xlabel("particles $N_p$")
    ax.set_ylabel("PSS [MiB]")
    ax.set_title(f"memory trace: {r0['set']}/{r0['case']}", fontsize=7)
    ax.legend()
    vp.save_diagnostic(fig, FIG / "tc_memory_trace")
    plt.close(fig)


# %% [markdown]
# ## LaTeX tables

# %%
def fmt_p(p, ci):
    return "--" if not np.isfinite(p) else (f"${p:.2f} \\pm {ci:.2f}$" if np.isfinite(ci) else f"${p:.2f}$")


rows = []
for _, f in fits.iterrows():
    rows.append({"set": f["set"].replace("_", "\\_"), "size": SIZE_AXES[f["x"]][0],
                 "component": LABELS[f["component"]], "range": f"{f['x_min']:.4g}--{f['x_max']:.4g}",
                 "exponent (95\\% CI)": fmt_p(f["p"], f["ci"]), "$R^2$": f"{f['r2']:.3f}", "runs": int(f["n"])})
for _, g in growth.iterrows():
    for tag, name in (("all", "all bins"), ("upper", "upper half")):
        if f"{tag}_p" in g and np.isfinite(g.get(f"{tag}_p", np.nan)):
            rows.append({"set": g["source"].replace("_", "\\_"), "size": "$N_p$ (per step, binned)",
                         "component": f"{LABELS[g['component']]} ({name})",
                         "range": f"{g[f'{tag}_x_min']:.3g}--{g[f'{tag}_x_max']:.3g}",
                         "exponent (95\\% CI)": fmt_p(g[f"{tag}_p"], g[f"{tag}_ci"]),
                         "$R^2$": f"{g[f'{tag}_r2']:.3f}", "runs": int(g[f"{tag}_n"])})
    if np.isfinite(g.get("floor_p", np.nan)):
        rows.append({"set": g["source"].replace("_", "\\_"), "size": "$N_p$ ($c_0 + cN^p$)",
                     "component": LABELS[g["component"]], "range": "",
                     "exponent (95\\% CI)": fmt_p(g["floor_p"], g["floor_ci"]), "$R^2$": "", "runs": ""})
exp_table = pd.DataFrame(rows)
vp.latex_table(exp_table, TAB / "tc_exponents.tex",
               caption="Empirical cost exponents $t \\propto x^p$ of one coupled step (least squares in log-log "
                       "over all repeats; 95\\% t-interval). Valid over the sampled range only.",
               label="tab:tc_exponents")

comp_rows = []
for _, s in summary.iterrows():
    rec = {"set": s["set"].replace("_", "\\_"), "case": s["case"].replace("_", "\\_"),
           "$N_\\mathrm{span}$": int(s["n_span"]), "DOF": int(s["n_structural_dof"]), "$p$": int(s["particles_per_step"]),
           "$\\Delta t$": f"{s['dt']:g}", "$\\bar N_p$": f"{s['n_particles_mean_measured']:.3g}",
           "step [s]": (f"{s['mean_step_s']:.3g} $\\pm$ {s['mean_step_s_ci']:.2g}" if np.isfinite(s["mean_step_s_ci"])
                        else f"{s['mean_step_s']:.3g}")}
    for c in COMPONENTS:
        rec[c.replace("_", " ")] = f"{100 * s[mean_col(c)] / s['mean_step_s']:.1f}"
    rec["start-up [s]"] = f"{s['t_launch_to_first_step_s']:.0f}"
    rec["peak PSS [MiB]"] = f"{s['m_peak_mib']:.0f}"
    comp_rows.append(rec)
vp.latex_table(pd.DataFrame(comp_rows), TAB / "tc_component_costs.tex",
               caption="Mean wall time of one coupled step ($\\pm$ 95\\% CI over repeats) and its split into "
                       "disjoint components [\\% of the step]; start-up = launch to first coupled step "
                       "(Julia loading/compilation, FEniCS and transfer-operator setup).",
               label="tab:tc_components")
summary.to_csv(TAB / "tc_case_summary.csv", index=False)
fits.to_csv(TAB / "tc_fits.csv", index=False)
growth.to_csv(TAB / "tc_particle_growth_fit.csv", index=False)
print(exp_table.to_string(index=False))
print(f"figures: {sorted(p.name for p in FIG.glob('tc_*.pdf'))}")
print(f"tables:  {sorted(p.name for p in TAB.glob('tc_*'))}")

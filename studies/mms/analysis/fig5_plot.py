"""Generate the six Fig. 5 panels from existing MMS result files only."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from matplotlib.ticker import FixedFormatter, FixedLocator, LogLocator, NullFormatter

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parent.parent
sys.path.insert(0, str(STUDY.parent / "common"))
import varflexi_post as vp  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


COLORS = {
    "u": "#0072B2", "theta": "#D55E00", "w": "#009E73", "gamma": "#0072B2",
    "force": "#D55E00", "edge": "#CC79A7", "omega": "#E69F00", "scalar": "#56B4E9",
    "control": "#000000",
}


def read(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def add(ax, x, y, label, color, marker="o", linestyle="-", *, open_marker=False, zorder=3):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & (x > 0) & np.isfinite(y) & (y > 0)
    if not ok.any():
        return
    x, y = x[ok], y[ok]
    x = x / x.max()
    ax.loglog(x, y, linestyle=linestyle, marker=marker, color=color,
              markerfacecolor="none" if open_marker else color,
              markeredgecolor=color, markeredgewidth=0.9, linewidth=1.0,
              markersize=3.5, label=label, zorder=zorder)


def slope_triangle(ax, order, x_right, y_right, ratio=1.8):
    """Draw a compact reference triangle; x is refinement scale, increasing right."""
    x_left = x_right / ratio
    y_left = y_right / ratio**order
    ax.plot([x_left, x_right, x_right, x_left], [y_left, y_left, y_right, y_left],
            color="#202020", linewidth=0.65, clip_on=True, zorder=2)
    ax.text(np.sqrt(x_left * x_right) * 0.94, np.sqrt(y_left * y_right), str(order),
            fontsize=6.8, ha="right", va="center", color="#202020")


def refinement_ticks(ax, fractions):
    labels = {0.0625: r"$1/16$", 0.125: r"$1/8$", 0.25: r"$1/4$", 0.5: r"$1/2$", 1.0: "$1$"}
    ax.xaxis.set_major_locator(FixedLocator(fractions))
    ax.xaxis.set_major_formatter(FixedFormatter([labels[x] for x in fractions]))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
    ax.xaxis.set_minor_formatter(NullFormatter())


def coupled_frame(results: Path, variant: str) -> pd.DataFrame | None:
    records = []
    for case_dir in sorted((results / "coupled" / variant).glob("level_*"),
                           key=lambda p: int(p.name.split("_")[1])):
        path = case_dir / "case_errors.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        level = data["level"]
        records.append({"1/r": 1.0 / level["r"], "r": level["r"], **data["final"],
                        "solid_e_w_max_t": data["time_max"]["solid_e_w"]})
    return pd.DataFrame(records) if records else None


def panel_label(ax, label):
    ax.text(0.985, 0.985, f"({label})", transform=ax.transAxes, ha="right", va="top",
            fontsize=8, fontweight="bold", zorder=10,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4})


def no_data(ax, text):
    ax.text(0.5, 0.5, f"{text}\nnot run", transform=ax.transAxes, ha="center", va="center")
    ax.set_axis_off()


def make_panels(results: Path):
    structural = results / "structural"
    transfer = results / "transfer"
    vpm = results / "vpm"
    spatial = read(structural / "structural_spatial.csv")
    temporal = read(structural / "structural_temporal_production_alpha.csv")
    scalar = read(structural / "scalar_genalpha_production.csv")
    vpm_spatial = read(vpm / "vpm_spatial.csv")
    vpm_temporal = read(vpm / "vpm_temporal_selfconvergence.csv")
    coupled = {v: coupled_frame(results, v) for v in
               ("two_way", "prescribed_structure", "bc_without_surface_velocity")}

    def panel_a(ax):
        if spatial is None:
            return no_data(ax, "structural spatial MMS")
        add(ax, spatial["h_span"], spatial["e_u"], r"$e_{u_0}$ ($L^2$)", COLORS["u"], "o")
        add(ax, spatial["h_span"], spatial["e_theta_y"], r"$e_{\theta_y}$ ($L^2$)", COLORS["theta"], "s")
        add(ax, spatial["h_span"], spatial["e_w_h1"], r"$|e_w|_{H^1}$", COLORS["w"], "^")
        ax.set_xlabel(r"$h/h_0$")
        ax.set_ylabel("relative error")
        refinement_ticks(ax, [0.125, 0.25, 0.5, 1.0])
        ax.set_ylim(top=ax.get_ylim()[1] * 30)
        slope_triangle(ax, 3, 0.96, 2.0e-4)
        slope_triangle(ax, 2, 0.96, 2.5e-3)

    def panel_b(ax):
        force_curves = (("crm", "CRM", "o", "-"), ("mc_crm", "MC-CRM", "s", "--"),
                        ("rbf", "RBF", "^", "-."))
        any_data = False
        for mode, label, marker, linestyle in force_curves:
            data = read(transfer / f"transfer_force_{mode}.csv")
            if data is not None:
                any_data = True
                add(ax, data["h_panel"], data["e_response_w"],
                    f"{label} force, plate $e_w$", COLORS["w"], marker, linestyle)
        for mode, label, marker in (("crm", "CRM", "D"), ("rbf", "RBF", "v")):
            displacement = read(transfer / f"transfer_displacement_{mode}.csv")
            if displacement is not None:
                any_data = True
                add(ax, displacement["h_panel"], displacement["e_le"],
                    rf"{label} displacement, $e_{{\mathrm{{LE}}}}$", COLORS["u"], marker)
        if not any_data:
            return no_data(ax, "interface transfer MMS")
        ax.set_xlabel(r"$h_{panel}/h_{panel,0}$")
        ax.set_ylabel("relative error")
        refinement_ticks(ax, [0.125, 0.25, 0.5, 1.0])
        ax.set_ylim(top=ax.get_ylim()[1] * 30)
        slope_triangle(ax, 3, 0.95, 3.0e-2, ratio=1.35)
        slope_triangle(ax, 2, 0.95, 1.0e-1, ratio=1.35)

    def panel_c(ax):
        if vpm_spatial is None:
            return no_data(ax, "rVPM spatial MMS")
        x = vpm_spatial["h"]
        add(ax, x, vpm_spatial["e_u"], r"$e_u$", COLORS["u"], "o")
        add(ax, x, vpm_spatial["e_omega"], r"$e_\omega$", COLORS["omega"], "s")
        ax.set_xlabel(r"particle spacing $\ell_p/\ell_{p,0}$")
        ax.set_ylabel("relative error")
        refinement_ticks(ax, [0.25, 0.5, 1.0])
        ax.set_ylim(top=ax.get_ylim()[1] * 30)
        ax.set_ylim(bottom=ax.get_ylim()[0] * 0.1)
        # sigma ~ h^0.75, so the leading O(sigma^2) smoothing term scales as h^1.5.
        slope_triangle(ax, 1.5, 0.94, 3.0)

    def panel_d(ax):
        if temporal is None:
            return no_data(ax, "structural temporal MMS")
        add(ax, temporal["dt"], temporal["e_u"], r"$e_{u_0}$", COLORS["u"], "o", "--", open_marker=True)
        add(ax, temporal["dt"], temporal["e_theta_y"], r"$e_{\theta_y}$", COLORS["theta"], "s", "--", open_marker=True)
        add(ax, temporal["dt"], temporal["e_w"], r"$e_w$", COLORS["w"], "^", "--", open_marker=True)
        if scalar is not None:
            add(ax, scalar["dt"], scalar["rel_err"], r"generalized-$\alpha$", COLORS["scalar"], "D", ":", open_marker=True)
        ax.set_xlabel(r"$\Delta t/\Delta t_0$")
        ax.set_ylabel("relative error")
        refinement_ticks(ax, [0.0625, 0.125, 0.25, 0.5, 1.0])
        ax.set_ylim(top=ax.get_ylim()[1] * 25)
        slope_triangle(ax, 2, 0.94, 2.0e-2)

    def panel_e(ax):
        if vpm_temporal is None:
            return no_data(ax, "rVPM temporal MMS")
        add(ax, vpm_temporal["dt"], vpm_temporal["self_diff_u"], r"$d_u$", COLORS["u"], "o", "--", open_marker=True)
        add(ax, vpm_temporal["dt"], vpm_temporal["self_diff_omega"], r"$d_\omega$", COLORS["omega"], "s", "--", open_marker=True)
        ax.set_xlabel(r"$\Delta t/\Delta t_0$")
        ax.set_ylabel("relative successive-step difference")
        refinement_ticks(ax, [0.25, 0.5, 1.0])
        ax.set_ylim(top=ax.get_ylim()[1] * 25)
        slope_triangle(ax, 3, 0.94, 4.0e-5)

    def panel_f(ax):
        two = coupled["two_way"]
        prescribed = coupled["prescribed_structure"]
        control = coupled["bc_without_surface_velocity"]
        if two is None or two.empty:
            return no_data(ax, "coupled FSI MMS")
        for df, tag, hollow in ((two, "two-way", False), (prescribed, "prescribed", True)):
            if df is None or df.empty:
                continue
            for col, symbol, color, marker in (
                ("e_gamma", r"$e_\Gamma$", COLORS["gamma"], "o"),
                ("e_force", r"$e_F$", COLORS["force"], "s"),
                ("e_edge_geometry", r"$e_{edge}$", COLORS["edge"], "D"),
            ):
                add(ax, df["1/r"], df[col], f"{symbol}, {tag}", color, marker,
                    "-" if not hollow else "--", open_marker=hollow)
        add(ax, two["1/r"], two["solid_e_w_max_t"], r"plate $e_w$, max$_t$", COLORS["w"], "^")
        if control is not None and not control.empty:
            add(ax, control["1/r"], control["e_gamma"],
                r"negative control, omit $\dot{x}_{cp}$", COLORS["control"], "o", ":")
        ax.set_xlabel(r"$1/r$")
        ax.set_ylabel("relative error")
        refinement_ticks(ax, [0.125, 0.25, 0.5, 1.0])
        ax.set_ylim(top=ax.get_ylim()[1] * 40)
        slope_triangle(ax, 1, 0.93, 4.0e-1)
        slope_triangle(ax, 2, 0.93, 1.5e-1)

    return [
        ("fig5a_structural_spatial", "a", panel_a),
        ("fig5b_transfer", "b", panel_b),
        ("fig5c_rvpm_spatial", "c", panel_c),
        ("fig5d_structural_temporal", "d", panel_d),
        ("fig5e_rvpm_temporal", "e", panel_e),
        ("fig5f_coupled_fsi", "f", panel_f),
    ]


def plot_fig5(results: Path, output_dir: Path) -> list[Path]:
    results, output_dir = Path(results), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    vp.set_style()
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "lines.linewidth": 1.0, "lines.markersize": 3.5,
        "axes.linewidth": 0.65, "legend.frameon": True,
    })
    panels = make_panels(results)
    created = []

    def finish(ax, letter, fontsize):
        panel_label(ax, letter)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper left", fontsize=fontsize, frameon=True, facecolor="white",
                      edgecolor="none", framealpha=0.94, handlelength=1.7,
                      labelspacing=0.3, borderpad=0.3, handletextpad=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(which="both", direction="in", top=False, right=False)

    fig, axes = plt.subplots(2, 3, figsize=(vp.DOUBLE_COLUMN, 0.66 * vp.DOUBLE_COLUMN))
    for (_, letter, draw), ax in zip(panels, axes.ravel()):
        draw(ax)
        finish(ax, letter, 6.8)
    fig.tight_layout(pad=0.75, w_pad=0.7, h_pad=0.8)
    path = vp.savefig(fig, output_dir / "fig5_mms")
    created.append(path)
    plt.close(fig)

    for name, letter, draw in panels:
        fig, ax = plt.subplots(figsize=(vp.SINGLE_COLUMN, 0.86 * vp.SINGLE_COLUMN))
        draw(ax)
        finish(ax, letter, 7.6)
        fig.tight_layout(pad=0.5)
        created.append(vp.savefig(fig, output_dir / name))
        plt.close(fig)
    return created


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=None,
                        help="existing MMS results directory (default: studies/mms/results)")
    parser.add_argument("--output-dir", type=Path, default=STUDY / "figures",
                        help="figure output directory (default: studies/mms/figures)")
    args = parser.parse_args(argv)
    cfg = yaml.safe_load((STUDY / "mms_config.yaml").read_text())
    results = args.results or (ROOT / cfg["output_dir"])
    paths = plot_fig5(results, args.output_dir)
    print("Wrote Fig. 5 PDFs:")
    for path in paths:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

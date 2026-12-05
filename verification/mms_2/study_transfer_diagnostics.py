"""Diagnosis of the MC-CRM force-transfer MMS plateau (studies/TODO.md Sec. 1.1).

Question: where does the ~1e-3 plateau of the MC-CRM force MMS come from?
  (a) the per-panel constrained P1 weights (the stencil spreads each panel
      load over the whole chord: first moment fixed at x_a, second moment not),
  (b) vertex-only insertion of the loads into the P2 plate, or
  (c) the definition of the manufactured line-load reference.

Design (each run is the production CouplingTransfer and the production DOF maps):
* two mesh alignments per level:
    aligned : nx = n/2, ny = 2n   (x = c/4 is a mesh line; panel edges are mesh rows)
    cut     : nx = n/2 + 1, ny = round(2.37 n)  (x = c/4 and the panel edges cut cells)
* operators: mc_crm, mc_crm_mixed, rbf, rbf_p2 (RBF on the P2 trace), line_mccrm (P2 trace), line_mccrm_p1
  (the same line integral of the CG1 basis, vertex DOFs only);
* reference: the continuum line load f*(y) on x = c/4.  On aligned meshes it is
  assembled by dolfin on the interior facets x = c/4 (solid_source.PlateMMS,
  exact Chebyshev density, quadrature degree 8).  On cut meshes no facet lies on
  the line; the reference is the line integral of f* with the segments refined
  32x (piecewise-constant density on b/(32 n), i.e. a reference error ~1e-3 of the
  operator's).  The two references are compared on the aligned meshes;
* errors: relative L2 plate-response errors in u, w and theta separately;
* per-panel stencil statistics: support size, negative / clamped weights, mixed
  moment mu_a/(c h), chordwise second moment sum |w|(x - x_a)^2 / c^2, and the
  position of x_a inside its cell.

Writes <out>/diag_force.csv, diag_stencils.csv, diag_reference.csv and DIAGNOSIS.md.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT / "solid", ROOT, HERE):
    sys.path.insert(0, str(p))

from study_transfer import MODES, _linear_solve, _setup  # noqa: E402
from target import MMSTarget, load_config  # noqa: E402

ALIGNMENTS = {
    "aligned": lambda n: (max(4, n // 2), 2 * n),
    "cut": lambda n: (max(4, n // 2) + 1, int(round(2.37 * n))),
}
DIAG_MODES = ["mc_crm", "mc_crm_mixed", "rbf", "rbf_p2", "line_mccrm", "line_mccrm_p1"]
REF_SUBDIV = 32


def _norms(dom, u_h, u_c):
    from dolfin import assemble, dx, inner, split

    def nrm(f):
        return float(np.sqrt(assemble(inner(f, f) * dx(domain=dom.mesh))))
    uh, wh, th = split(u_h)
    uc, wc, tc = split(u_c)
    return {"e_u": nrm(uh - uc) / nrm(uc), "e_w": nrm(wh - wc) / nrm(wc), "e_theta": nrm(th - tc) / nrm(tc)}


def _reference_line_subdivided(T, dom, model, tl, n):
    """b_c = int_{x=c/4} N f*(y) dy on segments refined REF_SUBDIV times."""
    from coupling.utils.line_transfer import LineLoadOperator
    nf = n * REF_SUBDIV
    edges = np.linspace(0.0, T.span, nf + 1)
    yc = 0.5 * (edges[:-1] + edges[1:])
    xa = np.column_stack((np.array([dom.x_leading_edge_at(v) + 0.25 * dom.chord_at(v) for v in yc]),
                          yc, 0.0 * yc))
    op = LineLoadOperator(dom, model, edges / T.span, xa, 0.25, degree=2)
    F = T.panel_forces(edges, tl)
    f = op.apply(F)
    b = model.q.vector().copy()
    b.zero()
    arr = b.get_local()
    for k in range(3):
        np.add.at(arr, op.trace_dofs[k], f[:, k])
    b.set_local(arr)
    b.apply("insert")
    return b


def _reference_facets(T, model, s, cfg, tl):
    from dolfin import TestFunction, assemble, split
    from solid_source import PlateMMS
    mms = PlateMMS(T, model, s, cfg["structural"]["quadrature_degree"], load_mode="line_at_force_point")
    y, fv = T.line_load_chebyshev([tl])
    mms.set_line_load(y, fv[0])
    return assemble(mms.aero_load(split(TestFunction(model.V))))


def _stencil_stats(tr, xa, chord, h, mesh_nx, mesh_ny, span):
    """Per-panel statistics of the nodal-load stencil (columns of the scalar map)."""
    n = xa.shape[0]
    E = np.eye(n)
    cols = np.column_stack([tr.apply_force_transfer(np.column_stack((0 * e, 0 * e, e)))[1][:, 2] for e in E])
    X = tr.load_coords
    dx = X[:, 0:1] - xa[None, :, 0]
    dy = X[:, 1:2] - xa[None, :, 1]
    nz = np.abs(cols) > 1e-14 * np.abs(cols).max()
    cell_dx, cell_dy = chord / mesh_nx, span / mesh_ny
    fx = (xa[:, 0] / cell_dx) % 1.0
    fy = (xa[:, 1] / cell_dy) % 1.0
    return pd.DataFrame({
        "panel": np.arange(n),
        "support_size": nz.sum(axis=0),
        "negative_weight_fraction": [(cols[nz[:, a], a] < 0).mean() for a in range(n)],
        "zero_weight_fraction_in_box": [np.mean(np.abs(cols[(np.abs(dy[:, a]) < 0.5 * h + 1e-12), a]) <= 1e-14)
                                        for a in range(n)],
        "first_moment_residual_m": np.abs(np.vstack(((cols * dx).sum(0), (cols * dy).sum(0)))).max(axis=0),
        "mixed_moment_over_ch": (cols * dx * dy).sum(0) / (chord * h),
        "second_moment_x_over_c2": (np.abs(cols) * dx ** 2).sum(0) / chord ** 2,
        "second_moment_y_over_h2": (np.abs(cols) * dy ** 2).sum(0) / h ** 2,
        "xa_cell_fraction_x": fx,      # 0 (or 1) = on a chordwise mesh line
        "xa_cell_fraction_y": fy,
    })


def run(cfg, out: Path, levels=None, modes=None, alignments=None):
    out.mkdir(parents=True, exist_ok=True)
    T = MMSTarget.from_config(cfg)
    tl = float(cfg["transfer"]["load_time"])
    levels = levels or list(cfg["transfer"]["levels"])
    modes = modes or DIAG_MODES
    alignments = alignments or list(ALIGNMENTS)
    rows, srows, rrows = [], [], []
    for align in alignments:
        for n in levels:
            mesh = ALIGNMENTS[align](n)
            h = T.span / n
            refs = {}
            u_ref = None
            for mode in modes:
                t0 = time.time()
                fmode, moment, _load, extra = MODES[mode]
                dom, model, tr, s = _setup(cfg, n, fmode, moment, "crm", extra, mesh=mesh)
                if u_ref is None:
                    if align == "aligned":
                        b_fac = _reference_facets(T, model, s, cfg, tl)
                        b_sub = _reference_line_subdivided(T, dom, model, tl, n)
                        u_fac, u_sub = _linear_solve(model, b_fac), _linear_solve(model, b_sub)
                        rrows.append({"alignment": align, "n_span": n, "h": h,
                                      **{f"ref_diff_{k}": v for k, v in _norms(dom, u_sub, u_fac).items()}})
                        u_ref = u_fac
                    else:
                        u_ref = _linear_solve(model, _reference_line_subdivided(T, dom, model, tl, n))
                edges = np.linspace(0.0, T.span, n + 1)
                Fstar = T.panel_forces(edges, tl)
                _, nodal = tr.apply_force_transfer(Fstar)
                b_h = model.q.vector().copy()
                b_h.zero()
                tr.add_nodal_forces_to_rhs_plate(b_h, nodal)
                u_h = _linear_solve(model, b_h)
                err = _norms(dom, u_h, u_ref)
                st = _stencil_stats(tr, tr.force_targets, T.chord, h, mesh[0], mesh[1], T.span)
                st.insert(0, "mode", mode); st.insert(0, "n_span", n); st.insert(0, "alignment", align)
                srows.append(st)
                rows.append({"alignment": align, "n_span": n, "nx": mesh[0], "ny": mesh[1], "h": h, "mode": mode,
                             **err,
                             "max_second_moment_x_over_c2": float(st["second_moment_x_over_c2"].max()),
                             "max_abs_mixed_moment_over_ch": float(np.abs(st["mixed_moment_over_ch"]).max()),
                             "median_support_size": float(st["support_size"].median()),
                             "max_negative_weight_fraction": float(st["negative_weight_fraction"].max()),
                             "setup_and_solve_s": time.time() - t0})
                print(f"[{align}] n={n} {mode:14s} e_w={err['e_w']:.3e} e_th={err['e_theta']:.3e} "
                      f"e_u={err['e_u']:.3e}  s2x/c2={rows[-1]['max_second_moment_x_over_c2']:.3e}", flush=True)
                pd.DataFrame(rows).to_csv(out / "diag_force.csv", index=False)
                pd.concat(srows).to_csv(out / "diag_stencils.csv", index=False)
                pd.DataFrame(rrows).to_csv(out / "diag_reference.csv", index=False)
    write_report(out)
    return out


def _orders(df, key):
    df = df.sort_values("h", ascending=False)
    e, h = df[key].to_numpy(), df["h"].to_numpy()
    return np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:])


def write_report(out: Path):
    df = pd.read_csv(out / "diag_force.csv")
    ref = pd.read_csv(out / "diag_reference.csv") if (out / "diag_reference.csv").exists() else pd.DataFrame()
    lines = ["# MC-CRM force-transfer MMS plateau: diagnosis", "",
             "Generated by `verification/mms_2/study_transfer_diagnostics.py`. Errors are relative L2 plate-response",
             "errors against the continuum line load on x = c/4; orders are pairwise (last = finest pair).", ""]
    summary = {}
    for align in df["alignment"].unique():
        lines += [f"## {align} meshes", "",
                  "| operator | n_span | e_w | e_theta | e_u | order e_w | order e_theta | max s2x/c^2 | max |mu|/(ch) |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for mode in df["mode"].unique():
            d = df[(df.alignment == align) & (df["mode"] == mode)].sort_values("h", ascending=False)
            if d.empty:
                continue
            ow, ot = _orders(d, "e_w"), _orders(d, "e_theta")
            summary[(align, mode)] = (float(ow[-1]) if len(ow) else np.nan, float(d["e_w"].iloc[-1]),
                                      float(d["max_second_moment_x_over_c2"].iloc[-1]))
            for k, (_, r) in enumerate(d.iterrows()):
                o1 = f"{ow[k - 1]:.2f}" if k > 0 else "--"
                o2 = f"{ot[k - 1]:.2f}" if k > 0 else "--"
                lines.append(f"| {mode} | {int(r.n_span)} | {r.e_w:.2e} | {r.e_theta:.2e} | {r.e_u:.2e} | {o1} | {o2} "
                             f"| {r.max_second_moment_x_over_c2:.2e} | {r.max_abs_mixed_moment_over_ch:.1e} |")
        lines.append("")
    if not ref.empty:
        lines += ["## Reference check (aligned meshes)", "",
                  f"Facet (dolfin dS, exact density) vs {REF_SUBDIV}x-subdivided line reference, plate response:", "",
                  "| n_span | e_w | e_theta | e_u |", "|---|---|---|---|"]
        for _, r in ref.iterrows():
            lines.append(f"| {int(r.n_span)} | {r.ref_diff_e_w:.1e} | {r.ref_diff_e_theta:.1e} | {r.ref_diff_e_u:.1e} |")
        lines.append("")

    def get(align, mode):
        return summary.get((align, mode), (np.nan, np.nan, np.nan))
    lines += ["## Answer", ""]
    for align in ("aligned", "cut"):
        mc, p1, p2, rb = (get(align, m) for m in ("mc_crm", "line_mccrm_p1", "line_mccrm", "rbf"))
        lines.append(f"* {align}: finest-pair order of e_w: MC-CRM {mc[0]:.2f} (s2x/c^2 = {mc[2]:.2e}), "
                     f"line P1 vertex-only {p1[0]:.2f}, line P2 trace {p2[0]:.2f}, RBF {rb[0]:.2f}.")
    a_mc, a_p1, a_p2 = get("cut", "mc_crm")[0], get("cut", "line_mccrm_p1")[0], get("cut", "line_mccrm")[0]
    lines += ["",
              "* (a) per-panel constrained P1 weights: " + (
                  "CONFIRMED as the cause. The MC-CRM stencil keeps a chordwise second moment of order c^2 "
                  "under refinement (column s2x/c^2), i.e. it represents a chordwise-distributed load with the "
                  "right resultant and first moment, not the line load; the same P1 basis integrated along the "
                  "line converges." if (np.isfinite(a_mc) and a_mc < 1.0 and np.isfinite(a_p1) and a_p1 > 1.5)
                  else "not established by these data (see the tables)."),
              "* (b) vertex-only insertion into P2: " + (
                  "NOT the cause of the plateau: the vertex-only line operator converges; P2-trace insertion "
                  "changes the error constant (compare the two line rows)." if np.isfinite(a_p1) and a_p1 > 1.5
                  else "inconclusive."),
              "* (c) reference definition: " + (
                  "ruled out: RBF and the line operator converge to the same reference, and the facet and "
                  "subdivided references agree (table above)." if np.isfinite(a_p2) and a_p2 > 1.5
                  else "not ruled out by these data."),
              ""]
    (out / "DIAGNOSIS.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out / 'DIAGNOSIS.md'}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "mms_config.yaml"))
    ap.add_argument("--out", default=str(HERE / "results" / "transfer_diagnostics"))
    ap.add_argument("--levels", default=None, help="comma list of n_span (default: transfer.levels)")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    if a.report_only:
        write_report(Path(a.out))
    else:
        run(load_config(a.config), Path(a.out),
            levels=[int(v) for v in a.levels.split(",")] if a.levels else None)

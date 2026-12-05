"""Standalone interface-transfer MMS for CRM, MC-CRM and RBF (production CouplingTransfer).

Force transfer: the exact panel resultants F*_j = int_panel f*(y) dy of the
manufactured line load are mapped to nodal loads by the production operator
and inserted with the production DOF maps.  Their accuracy is measured in the
structural response: the linear plate problem K u = b is solved for the
transferred load b_h and for the continuum load b_c that the operator is meant
to represent (CRM: pressure uniform over the chord; MC-CRM and RBF: line load
on the bound-vortex line x = c/4 where the lifting-line force acts), and
||u_h - u_c|| / ||u_c|| is reported.

Displacement transfer: an exact plate field is projected onto the P2 space and
sent through the production geometry transfer; LE/TE station displacements are
compared with the exact edge displacements.

RBF (audit F15): a true Wendland-C2 interpolant with linear augmentation over
the interface nodes (displacement), and its transpose for the loads
(conservative). The support radius is max(rbf_radius, 3 h), so the coarse
levels are in the stationary regime (r ~ h, where compactly supported RBF
interpolation saturates) and the fine ones at the fixed configured radius;
the radius used is written to the tables.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "solid"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from convergence import dump_json, plot_convergence, print_table, verdict, write_table  # noqa: E402
from target import MMSTarget, config_dir_of, load_config  # noqa: E402

# mode -> (force_transfer_mode, MC-CRM moment constraint, continuum reference, extra CouplingTransfer kwargs)
MODES = {"crm": ("crm", False, "uniform_chord", {}),
         "mc_crm": ("crm", True, "line_at_force_point", {}),
         "mc_crm_mixed": ("crm", True, "line_at_force_point", {"crm_mixed_moment_constraint": True}),
         "rbf": ("rbf", False, "line_at_force_point", {}),
         # Wendland-C2 RBF with source points on the P2 trace (vertices + edge midpoints, TODO 1.5)
         "rbf_p2": ("rbf", False, "line_at_force_point", {"rbf_source_space": "p2_trace"}),
         # consistent line load on the bound-vortex line, assembled on the P2 trace DOFs
         "line_mccrm": ("line_mccrm", False, "line_at_force_point", {"line_trace_degree": 2}),
         # diagnostic: the same line integral of the CG1 basis, inserted at vertex DOFs only
         "line_mccrm_p1": ("line_mccrm", False, "line_at_force_point", {"line_trace_degree": 1})}


# displacement mode -> (displacement_transfer_mode, extra CouplingTransfer kwargs)
DISP_MODES = {"crm": ("crm", {}), "rbf": ("rbf", {}), "trace": ("trace", {}),
              "rbf_p2": ("rbf", {"rbf_source_space": "p2_trace"})}


def _setup(cfg, n, force_mode, moment, disp_mode, extra=None, mesh=None):
    from dolfin import Constant
    from utils import ReissnerMindlinModel, SolidDomain
    from coupling.utils.coupling_transfer import CouplingTransfer
    # Same config directory as the manufactured target (cfg['config_dir']).
    cdir = config_dir_of(cfg)
    s = yaml.safe_load((cdir / "solid_params.yaml").read_text())
    c = yaml.safe_load((cdir / "coupling_params.yaml").read_text())
    dom = SolidDomain(span=s["span"], root_chord=s["root_chord"], tip_chord=s["tip_chord"],
                      thickness_ratio=s["thickness_ratio"], leading_edge_sweep=s.get("leading_edge_sweep", 0.0),
                      nx=(mesh or (max(4, n // 2), 2 * n))[0], ny=(mesh or (max(4, n // 2), 2 * n))[1],
                      n_span_comm=n, span_sampling_mode="midpoint")
    model = ReissnerMindlinModel(domain=dom, E=s["E"], nu=s["nu"], rho_s=s["rho_s"], eta_m=s["eta_m"],
                                 eta_k=s["eta_k"], kappa_shear=s["kappa_shear"], dt=Constant(1e-3),
                                 alpha_m=0.5, alpha_f=0.5)
    fl = yaml.safe_load((cdir / "fluid_params.yaml").read_text())
    tr = CouplingTransfer(domain=dom, model=model, eta_span_comm=dom.eta_span_comm,
                          eta_cp=float(fl.get("eta_cp", 0.75)),
                          eta_force=float(fl.get("eta_force", fl.get("eta_bv", 0.25))),
                          force_transfer_mode=force_mode, displacement_transfer_mode=disp_mode,
                          crm_moment_conservative=moment, rbf_radius=c.get("rbf_radius", 0.03),
                          rbf_neighbors=c.get("rbf_neighbors", 24), max_abs_force_component=None,
                          **(extra or {}))
    return dom, model, tr, s


def _linear_solve(model, b):
    from dolfin import Function, assemble, solve
    K = assemble(model.stiffness_form(model.dq_trial, model.q_test))
    bb = b.copy()
    for bc in model.bcs:
        bc.apply(K, bb)
    u = Function(model.V)
    solve(K, u.vector(), bb, "mumps")
    return u


def force_study(cfg, out: Path) -> dict:
    from dolfin import TestFunction, assemble, inner, split
    from solid_source import PlateMMS
    T = MMSTarget.from_config(cfg)
    tl = float(cfg["transfer"]["load_time"])
    res = {}
    for mode in cfg["transfer"]["modes"]:
        fmode, moment, load_mode, extra = MODES[mode]
        rows = []
        for n in cfg["transfer"]["levels"]:
            t0 = time.time()
            dom, model, tr, s = _setup(cfg, n, fmode, moment, "crm", extra)
            edges = np.linspace(0.0, T.span, n + 1)
            Fstar = T.panel_forces(edges, tl)
            _, nodal = tr.apply_force_transfer(Fstar)
            b_h = model.q.vector().copy(); b_h.zero()
            dux, duy, dw = model.extract_dof_maps()
            tr.add_nodal_forces_to_rhs_plate(b_h, nodal, tr.interface_node_ids, dux, duy, dw)
            mms = PlateMMS(T, model, s, cfg["structural"]["quadrature_degree"], load_mode=load_mode)
            y, fv = T.line_load_chebyshev([tl])
            mms.set_line_load(y, fv[0])
            b_c = assemble(mms.aero_load(split(TestFunction(model.V))))
            u_h = _linear_solve(model, b_h); u_c = _linear_solve(model, b_c)
            from dolfin import dx
            def nrm(f):
                return float(np.sqrt(assemble(inner(f, f) * dx(domain=dom.mesh))))
            uh, wh, th = split(u_h); uc, wc, tc = split(u_c)
            total_h = np.asarray(nodal).sum(axis=0); total_c = Fstar.sum(axis=0)
            rows.append({"n_span": n, "h": T.span / n, "rbf_radius_used": tr.rbf_radius if fmode == "rbf" else float("nan"),
                         "e_response_w": nrm(wh - wc) / nrm(wc), "e_response_theta": nrm(th - tc) / nrm(tc),
                         "e_response_u": nrm(uh - uc) / nrm(uc),
                         "resultant_rel_error": float(np.linalg.norm(total_h - total_c) / np.linalg.norm(total_c)),
                         "wall_s": time.time() - t0})
            print(f"  force[{mode}] n={n}: e_w={rows[-1]['e_response_w']:.3e} ({time.time()-t0:.1f}s)")
        h = [r["h"] for r in rows]
        cols = {k: [r[k] for r in rows] for k in ("e_response_w", "e_response_theta", "e_response_u")}
        ver = {k: verdict(h, v, 2.0) for k, v in cols.items()}
        write_table(out / f"transfer_force_{mode}.csv", "h_panel", h, cols,
                    extra={"n_span": [r["n_span"] for r in rows],
                           "rbf_radius_used": [f"{r['rbf_radius_used']:.4g}" for r in rows],
                           "resultant_rel_error": [f"{r['resultant_rel_error']:.3e}" for r in rows]})
        plot_convergence(out / f"transfer_force_{mode}", h, cols, 2.0, "panel width b/n_span [m]",
                         f"Force transfer [{mode}] vs continuum {load_mode} load (plate response)")
        print_table(f"force transfer [{mode}] (target: {load_mode})", "h", h, cols, ver)
        res[mode] = {"load_model": load_mode, "rows": rows, "verdicts": ver}
    return res


def displacement_study(cfg, out: Path) -> dict:
    from solid_source import PlateMMS
    T = MMSTarget.from_config(cfg)
    tl = float(cfg["transfer"]["load_time"])
    res = {}
    for mode in cfg["transfer"]["displacement_modes"]:
        rows = []
        for n in cfg["transfer"]["levels"]:
            dmode, dextra = DISP_MODES[mode]
            dom, model, tr, s = _setup(cfg, n, "crm", False, dmode, dextra)
            mms = PlateMMS(T, model, s, cfg["structural"]["quadrature_degree"], load_mode=None)
            q = mms.project_exact(tl)
            dux, duy, dw = model.extract_dof_maps()
            nodal = tr.get_nodal_displacements_plate(q, tr.interface_node_ids, dux, duy, dw)
            u_le, u_te, _, _ = tr.apply_geometry_transfer(q, fallback_tree=tr.interface_tree, fallback_vals=nodal)
            y = dom.eta_span_comm * T.span
            ex_le = T.surface_point(0.0 * y, y, tl) - T.surface_point(0.0 * y, y, 0.0)
            ex_te = T.surface_point(T.chord + 0.0 * y, y, tl) - T.surface_point(T.chord + 0.0 * y, y, 0.0)
            # Diagnostic: the same transfer through the LEGACY DOF map (node ids of
            # the collapsed w space used to index the per-component dofmaps),
            # which production used before audit F9. Production now matches the
            # interface DOFs by coordinate (tr.interface_dofs).
            qa = q.vector().get_local()
            legacy = [dux[tr.interface_node_ids], duy[tr.interface_node_ids], dw[tr.interface_node_ids]]
            nodal_legacy = np.column_stack([qa[d] for d in legacy])
            le_f, te_f, _, _ = tr.apply_geometry_transfer(q, fallback_tree=tr.interface_tree, fallback_vals=nodal_legacy)
            fixed = list(tr.interface_dofs)
            def rel(a, b):
                return float(np.linalg.norm(a - b) / np.linalg.norm(b))
            rows.append({"n_span": n, "h": T.span / n, "rbf_radius_used": tr.rbf_radius, "e_le": rel(u_le, ex_le), "e_te": rel(u_te, ex_te),
                         "e_le_legacy_dofmap": rel(le_f, ex_le), "e_te_legacy_dofmap": rel(te_f, ex_te),
                         "dofmap_mismatches": int(np.sum(np.any(np.column_stack(fixed) != np.column_stack(
                             [dux[tr.interface_node_ids], duy[tr.interface_node_ids], dw[tr.interface_node_ids]]), axis=1)))})
            print(f"  disp[{mode}] n={n}: e_le={rows[-1]['e_le']:.3e} e_te={rows[-1]['e_te']:.3e} "
                  f"(legacy map: {rows[-1]['e_le_legacy_dofmap']:.3e}), legacy-map mismatched nodes={rows[-1]['dofmap_mismatches']}")
        h = [r["h"] for r in rows]
        keys = ("e_le", "e_te", "e_le_legacy_dofmap", "e_te_legacy_dofmap") if mode == "crm" else ("e_le", "e_te")
        cols = {k: [r[k] for r in rows] for k in keys}
        ver = {k: verdict(h, v, 2.0) for k, v in cols.items()}
        write_table(out / f"transfer_displacement_{mode}.csv", "h_panel", h, cols,
                    extra={"n_span": [r["n_span"] for r in rows],
                           **({} if mode == "crm" else {"rbf_radius_used": [f"{r['rbf_radius_used']:.4g}" for r in rows]}),
                           **({"dofmap_mismatches": [r["dofmap_mismatches"] for r in rows]} if mode == "crm" else {})})
        plot_convergence(out / f"transfer_displacement_{mode}", h, cols, 2.0, "panel width b/n_span [m]",
                         f"Displacement transfer [{mode}]: LE/TE station error" + (" (production vs legacy DOF map)" if mode == "crm" else " (Wendland C2 + linear interpolant, r = max(rbf_radius, 3h))"))
        print_table(f"displacement transfer [{mode}]", "h", h, cols, ver)
        res[mode] = {"rows": rows, "verdicts": ver}
    return res


def run(cfg, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    summary = {"force": force_study(cfg, out), "displacement": displacement_study(cfg, out)}
    dump_json(out / "transfer_summary.json", summary)
    return summary


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "mms_config.yaml"))
    ap.add_argument("--out", default=str(HERE / "results" / "transfer"))
    a = ap.parse_args()
    run(load_config(a.config), Path(a.out))

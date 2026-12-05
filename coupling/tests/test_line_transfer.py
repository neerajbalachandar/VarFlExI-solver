"""Regression tests for the line load transfer (line_mccrm) and the P2 trace geometry.

Run:  source studies/common/env.sh && python coupling/tests/test_line_transfer.py
(or pytest).  Every check is a CG1-vs-CG2 statement of studies/TODO.md Sec. 1.5:
partition of unity, affine (CG1) / quadratic (CG2) reproduction, resultant and
moment conservation about the force points, correct loading of the P2
edge-midpoint DOFs (against an independent dolfin facet assembly), exact
geometry evaluation, the unchanged CRM and CG1-RBF paths, and the RBF on the P2
trace (rbf_source_space: p2_trace).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "solid", ROOT):
    sys.path.insert(0, str(p))

TOL = 1e-12


def _level(nx, ny, n):
    from dolfin import Constant, set_log_level
    from utils import ReissnerMindlinModel, SolidDomain
    set_log_level(40)
    dom = SolidDomain(span=0.8, root_chord=0.12, tip_chord=0.12, thickness_ratio=0.12, leading_edge_sweep=0.0,
                      nx=nx, ny=ny, n_span_comm=n, span_sampling_mode="midpoint")
    model = ReissnerMindlinModel(domain=dom, E=3e10, nu=0.35, rho_s=1600, eta_m=0, eta_k=0,
                                 kappa_shear=5 / 6, dt=Constant(1e-3))
    return dom, model


def _transfer(dom, model, force_mode, disp_mode="crm", degree=2, rbf_source_space="cg1"):
    from coupling.utils.coupling_transfer import CouplingTransfer
    return CouplingTransfer(domain=dom, model=model, eta_span_comm=dom.eta_span_comm, eta_cp=0.75, eta_force=0.25,
                            force_transfer_mode=force_mode, displacement_transfer_mode=disp_mode,
                            crm_moment_conservative=True, line_trace_degree=degree, max_abs_force_component=None,
                            rbf_radius=0.03, rbf_source_space=rbf_source_space)


MESHES = {"aligned": (8, 32, 16), "cut": (9, 37, 16)}


def test_conservation_and_reproduction():
    for name, (nx, ny, n) in MESHES.items():
        dom, model = _level(nx, ny, n)
        for degree in (1, 2):
            tr = _transfer(dom, model, "line_mccrm", degree=degree)
            W = tr.line_operator.W.toarray()
            X = tr.load_coords
            xa = tr.force_targets[:, :2]
            assert np.max(np.abs(W.sum(axis=0) - 1.0)) < TOL, (name, degree, "partition of unity")
            for k in range(2):   # first moment about the force point (affine reproduction)
                assert np.max(np.abs((W * (X[:, k:k + 1] - xa[None, :, k])).sum(axis=0))) < TOL, (name, degree, k)
            if degree == 2:      # quadratic reproduction: mixed and chordwise second moments vanish on x = x_a
                xi = X[:, 0:1] - xa[None, :, 0]
                et = X[:, 1:2] - xa[None, :, 1]
                assert np.max(np.abs((W * xi * et).sum(axis=0))) < TOL, (name, "mixed moment")
                assert np.max(np.abs((W * xi * xi).sum(axis=0))) < TOL, (name, "chordwise second moment")
            F = np.random.default_rng(1).standard_normal((n, 3))
            _, f = tr.apply_force_transfer(F)
            X3 = np.column_stack((X, np.zeros(len(X))))
            xa3 = tr.force_targets
            assert np.linalg.norm(f.sum(0) - F.sum(0)) < 1e-13 * np.linalg.norm(F.sum(0)) + TOL
            Mf = np.cross(xa3, F).sum(0)
            assert np.linalg.norm(np.cross(X3, f).sum(0) - Mf) < 1e-12 * np.linalg.norm(Mf) + TOL


def test_midpoint_dofs_against_facet_assembly():
    """On an aligned mesh x = c/4 is a mesh line: dolfin's interior-facet assembly of the
    piecewise-constant line load is an independent reference for every P2 DOF."""
    from dolfin import (Measure, MeshFunction, TestFunction, UserExpression, as_vector, assemble, avg, dot,
                        facets, split)
    dom, model = _level(8, 32, 16)
    tr = _transfer(dom, model, "line_mccrm", degree=2)
    F = np.random.default_rng(2).standard_normal((16, 3))
    h = 0.8 / 16
    markers = MeshFunction("size_t", dom.mesh, 1, 0)
    for fct in facets(dom.mesh):
        if abs(fct.midpoint().x() - 0.03) < 1e-10 and not fct.exterior():
            markers[fct] = 1
    dS1 = Measure("dS", domain=dom.mesh, subdomain_data=markers)

    class P(UserExpression):
        def eval(self, v, x):
            v[:] = F[min(int(x[1] / h), 15)] / h

        def value_shape(self):
            return (3,)
    du, dw, _ = split(TestFunction(model.V))
    ref = assemble(dot(avg(P(degree=0)), avg(as_vector((du[0], du[1], dw)))) * dS1(1),
                   form_compiler_parameters={"quadrature_degree": 4}).get_local()
    b = model.q.vector().copy()
    b.zero()
    _, f = tr.apply_force_transfer(F)
    tr.add_nodal_forces_to_rhs_plate(b, f)
    got = b.get_local()
    assert np.max(np.abs(got - ref)) < 1e-12 * np.max(np.abs(ref)), np.max(np.abs(got - ref))
    # the edge-midpoint DOFs carry load (vertex-only insertion would leave them empty)
    w_dofs = tr.load_trace_dofs[2]
    loaded = np.abs(got[w_dofs]) > 1e-14
    V = model.V
    X = V.tabulate_dof_coordinates().reshape((-1, 2))[w_dofs]
    vert = {tuple(np.round(c, 12)) for c in dom.mesh.coordinates()}
    is_mid = np.array([tuple(np.round(c, 12)) not in vert for c in X])
    assert np.any(loaded & is_mid), "no edge-midpoint DOF is loaded"


def test_trace_geometry_exact_for_quadratics():
    from dolfin import Expression, interpolate
    dom, model = _level(9, 37, 16)
    tr = _transfer(dom, model, "line_mccrm", disp_mode="trace")
    q = interpolate(Expression(("0.01 + 0.2*x[0]*x[1]", "-0.03*x[1]*x[1]", "0.05*x[1]*x[1] - 0.4*x[0]*x[1] + 0.1*x[0]",
                                "0", "0"), degree=2), model.V)
    le, te, _, _ = tr.apply_geometry_transfer(q)
    for pts, val in ((tr.le_targets, le), (tr.te_targets, te)):
        x, y = pts[:, 0], pts[:, 1]
        ex = np.column_stack((0.01 + 0.2 * x * y, -0.03 * y * y, 0.05 * y * y - 0.4 * x * y + 0.1 * x))
        assert np.max(np.abs(val - ex)) < 1e-13, np.max(np.abs(val - ex))


def test_crm_path_unchanged():
    """crm keeps its CG1 interface trace and DOF map (bitwise-unchanged production path)."""
    dom, model = _level(8, 32, 16)
    tr = _transfer(dom, model, "crm")
    assert tr.load_trace_dofs is tr.interface_dofs
    assert tr.line_operator is None


def test_rbf_cg1_path_unchanged():
    """rbf with the default rbf_source_space=cg1: CG1 vertex trace, interpolant on the vertices."""
    from coupling.utils.rbf_transfer import RBFInterpolation
    dom, model = _level(9, 37, 16)
    tr = _transfer(dom, model, "rbf", disp_mode="rbf")
    assert tr.load_trace_dofs is tr.interface_dofs
    H_ref = RBFInterpolation(tr.interface_coords[:, :2], 0.03).evaluation_matrix(tr.force_targets[:, :2])
    assert np.array_equal(tr.rbf_backend.H, H_ref)


def test_rbf_p2_trace():
    """rbf_source_space=p2_trace (TODO 1.5): loads on the P2 trace DOFs (edge midpoints included),
    force and moment conserved about the force points, affine fields reproduced by the force-point
    and LE/TE (geometry) interpolants."""
    from dolfin import Expression, interpolate
    for name, (nx, ny, n) in MESHES.items():
        dom, model = _level(nx, ny, n)
        tr = _transfer(dom, model, "rbf", disp_mode="rbf", rbf_source_space="p2_trace")
        X = tr.load_coords
        assert X.shape[0] == len(tr.load_trace_dofs[0]) > tr.interface_coords.shape[0], name
        H = tr.rbf_backend.H                          # n_force x n_trace
        xa = tr.force_targets[:, :2]
        assert np.max(np.abs(H.sum(axis=1) - 1.0)) < 1e-11, (name, "constants")
        for k in range(2):
            assert np.max(np.abs(H @ X[:, k] - xa[:, k])) < 1e-11, (name, "affine", k)
        F = np.random.default_rng(3).standard_normal((n, 3))
        _, f = tr.apply_force_transfer(F)
        X3 = np.column_stack((X, np.zeros(len(X))))
        assert np.linalg.norm(f.sum(0) - F.sum(0)) < 1e-11 * np.linalg.norm(F.sum(0))
        Mf = np.cross(tr.force_targets, F).sum(0)
        assert np.linalg.norm(np.cross(X3, f).sum(0) - Mf) < 1e-11 * np.linalg.norm(Mf)
        b = model.q.vector().copy()
        b.zero()
        tr.add_nodal_forces_to_rhs_plate(b, f)
        got = b.get_local()
        vert = {tuple(np.round(c, 12)) for c in dom.mesh.coordinates()}
        is_mid = np.array([tuple(np.round(c, 12)) not in vert for c in X])
        # On the aligned mesh every force point is a vertex, where the interpolant is a unit
        # vector (the load goes to that vertex); on the cut mesh midpoints must carry load.
        if name == "cut":
            assert np.any(np.abs(got[tr.load_trace_dofs[2]][is_mid]) > 1e-14), (name, "no edge-midpoint load")
        q = interpolate(Expression(("0.01 + 0.2*x[0]", "-0.03*x[1]", "0.05*x[1] - 0.4*x[0] + 0.1", "0", "0"),
                                   degree=1), model.V)
        le, te, _, _ = tr.apply_geometry_transfer(q)
        for pts, val in ((tr.le_targets, le), (tr.te_targets, te)):
            x, y = pts[:, 0], pts[:, 1]
            ex = np.column_stack((0.01 + 0.2 * x, -0.03 * y, 0.05 * y - 0.4 * x + 0.1))
            assert np.max(np.abs(val - ex)) < 1e-11, (name, np.max(np.abs(val - ex)))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")

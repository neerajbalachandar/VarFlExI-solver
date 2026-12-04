"""Consistent line-load transfer for the lifting-surface force (``line_mccrm``).

The Kutta--Joukowski force of panel ``a`` acts on its bound-vortex segment
Gamma_a (the force line at chord fraction ``eta``, 1/4 by default).  The
structural load is assembled from that line directly,

    b_i = sum_a int_{Gamma_a} N_i(x) p_a(s) ds ,     sum_i b_i = sum_a F_a ,

with ``N_i`` the Lagrange basis of the plate's transverse/in-plane trace space
(P2 by default: vertex AND edge-midpoint DOFs) and ``p_a`` the force density
reconstructed from the panel resultant F_a: constant along the segment, or
affine when the aerodynamic force point does not sit at the segment midpoint
(then p_a is the unique affine density with resultant F_a and centroid x_a).

Properties (proved in studies/work_conservation/THEORY.md, verified in
studies/work_conservation/operator_verification.py):

* force conservation: sum_i N_i = 1  ->  sum_i b_i = sum_a F_a  (round-off);
* moment conservation about the force points: sum_i x_i N_i = x  ->
  sum_i x_i x b_i = sum_a x_a x F_a  (round-off), because the density
  centroid is x_a;
* zero mixed moment about x_a for a straight unswept force line (the stencil
  lies on x = x_a), so no extra constraint is needed on non-matching meshes;
* consistency: b is the Galerkin load of a piecewise-constant (or affine)
  line density, so the plate response converges to that of the continuum
  line load as the density reconstruction converges (O(h^2)).

Consistent P2 nodal loads are not sign-definite (an edge-midpoint basis
function dominates near the line, vertex weights can be negative).  Negative
weights are reported, not suppressed: suppressing them would break the
polynomial reproduction that gives the two conservation properties above.

The segment / triangle common refinement is built per panel: every cell whose
closure meets the segment contributes a parameter interval; the union of the
interval end points partitions [0, 1]; each sub-interval is integrated in ONE
cell containing it (the basis is continuous, so a sub-interval lying on an
edge shared by two cells is not counted twice).  Coverage of every segment is
checked and failures raise.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csc_matrix
from scipy.spatial import cKDTree

# 3-point Gauss-Legendre on [0, 1]: exact for degree 5 (P2 basis x affine density).
_GL_T = 0.5 * (1.0 + np.array([-np.sqrt(3.0 / 5.0), 0.0, np.sqrt(3.0 / 5.0)]))
_GL_W = 0.5 * np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])


def p2_trace(model):
    """P2 trace of the plate: coordinates of the scalar CG2 nodes (vertices and edge
    midpoints) and the coordinate-matched parent DOFs of (u_x, u_y, w) at them."""
    V = model.V
    gdim = model.domain.mesh.geometry().dim()
    S = V.sub(1)                                       # w: scalar CG2 (subspace view)
    s_dofs = np.asarray(S.dofmap().dofs(), dtype=np.int64)
    X_all = V.tabulate_dof_coordinates().reshape((-1, gdim))
    coords = X_all[s_dofs, :2].copy()
    local = {int(d): k for k, d in enumerate(s_dofs)}   # parent w dof -> trace index
    trace_dofs = []
    for path in ((0, 0), (0, 1), (1,)):
        Sub = V
        for k in path:
            Sub = Sub.sub(k)
        dofs = np.asarray(Sub.dofmap().dofs(), dtype=np.int64)
        dist, loc = cKDTree(X_all[dofs, :2]).query(coords, k=1)
        if dist.max() > 1.0e-10:
            raise RuntimeError(f"P2 trace DOF map for sub-space {path}: mismatch {dist.max():.3e}")
        if len(np.unique(loc)) != len(loc):
            raise RuntimeError(f"P2 trace DOF map for sub-space {path} is not one-to-one")
        trace_dofs.append(dofs[loc])
    return coords, tuple(trace_dofs), S, local


class TraceEvaluation:
    """Exact evaluation of the P2 displacement field at given points (geometry map
    ``displacement_transfer_mode: trace``): E (n_points x n_trace), u(points) = E @ u_trace.

    Reproduces every quadratic field (so every rigid and affine motion) exactly;
    the station values carry only the P2 interpolation error O(h^3)."""

    def __init__(self, model, points):
        from dolfin import Cell, Point

        mesh = model.domain.mesh
        self.coords, self.trace_dofs, S, local = p2_trace(model)
        element, dofmap = S.element(), S.dofmap()
        tree = mesh.bounding_box_tree()
        pts = np.asarray(points, dtype=float)[:, :2]
        rows, cols, vals = [], [], []
        for k, p in enumerate(pts):
            c_idx = tree.compute_first_entity_collision(Point(float(p[0]), float(p[1])))
            if c_idx >= mesh.num_cells():
                # tolerate points on the boundary within round-off: nudge inward
                q = p + 1e-12 * (np.mean(mesh.coordinates(), axis=0)[:2] - p)
                c_idx = tree.compute_first_entity_collision(Point(float(q[0]), float(q[1])))
                if c_idx >= mesh.num_cells():
                    raise RuntimeError(f"geometry point {p} is outside the plate mesh")
            cell = Cell(mesh, c_idx)
            phi = np.asarray(element.evaluate_basis_all(p, cell.get_vertex_coordinates(), cell.orientation()))
            idx = [local[int(d)] for d in dofmap.cell_dofs(c_idx)]
            rows.extend([k] * len(idx))
            cols.extend(idx)
            vals.extend(phi.tolist())
        self.E = csc_matrix((vals, (rows, cols)), shape=(len(pts), len(self.coords))).tocsr()
        self.max_partition_of_unity_error = float(np.max(np.abs(np.asarray(self.E.sum(axis=1)).ravel() - 1.0)))
        if self.max_partition_of_unity_error > 1e-10:
            raise RuntimeError(f"trace evaluation: partition of unity error {self.max_partition_of_unity_error:.3e}")

    def apply(self, trace_values):
        return np.asarray(self.E @ np.asarray(trace_values, dtype=float).reshape(-1, 3))


class LineLoadOperator:
    """Scalar weight matrix W (n_trace x n_panels): nodal force = W @ F (per component)."""

    def __init__(self, domain, model, span_edges_eta, force_points, eta_line, degree=2,
                 interface_dofs=None, interface_coords=None, centroid_tol=1.0 / 6.0):
        from dolfin import Cell, FunctionSpace, cells

        self.domain = domain
        self.degree = int(degree)
        if self.degree not in (1, 2):
            raise ValueError("line transfer trace degree must be 1 (vertex DOFs) or 2 (P2 trace DOFs)")
        self.eta_line = float(eta_line)
        mesh = domain.mesh
        V = model.V
        gdim = mesh.geometry().dim()

        # Scalar space S whose basis is integrated, and the parent DOFs of
        # (u_x, u_y, w) at each S node (coordinate-matched, audit F9).
        if self.degree == 2:
            trace_coords, self.trace_dofs, S, local = p2_trace(model)
            element = S.element()
            dofmap = S.dofmap()

            def cell_trace_index(cell_index):
                return np.array([local[int(d)] for d in dofmap.cell_dofs(cell_index)], dtype=np.int64)
        else:
            # Vertex DOFs, in the same order as the CRM force space / interface nodes.
            if interface_dofs is None or interface_coords is None:
                raise ValueError("degree 1 needs the coordinate-matched interface DOFs")
            S = FunctionSpace(mesh, "CG", 1)
            cg1_coords = S.tabulate_dof_coordinates().reshape((-1, gdim))[:, :2]
            if not np.allclose(cg1_coords, np.asarray(interface_coords)[:, :2], atol=1e-12):
                raise RuntimeError("CG1 dof ordering differs from the interface node ordering")
            trace_coords = cg1_coords.copy()
            self.trace_dofs = tuple(np.asarray(d, dtype=np.int64) for d in interface_dofs)
            element = S.element()
            dofmap = S.dofmap()

            def cell_trace_index(cell_index):
                return np.asarray(dofmap.cell_dofs(cell_index), dtype=np.int64)

        self.trace_coords = trace_coords
        n_trace = trace_coords.shape[0]

        # Panels: force-line segments between consecutive span edges.
        span = float(domain.span)
        edges = np.asarray(span_edges_eta, dtype=float) * span
        force_points = np.asarray(force_points, dtype=float)
        n_panels = len(edges) - 1
        if force_points.shape[0] != n_panels:
            raise ValueError(f"{force_points.shape[0]} force points for {n_panels} panels")

        cell_list = [(c.index(), c.entities(0).copy()) for c in cells(mesh)]
        coords = mesh.coordinates()
        cell_tris = np.array([coords[v, :2] for _, v in cell_list])
        cell_mins = cell_tris.min(axis=1)
        cell_maxs = cell_tris.max(axis=1)

        rows, cols, vals = [], [], []
        self.segments = np.zeros((n_panels, 2, 2))
        self.segment_lengths = np.zeros(n_panels)
        self.density_slope = np.zeros(n_panels)
        n_pieces = 0
        for a in range(n_panels):
            y0, y1 = edges[a], edges[a + 1]
            p0 = np.array([domain.x_leading_edge_at(y0) + self.eta_line * domain.chord_at(y0), y0])
            p1 = np.array([domain.x_leading_edge_at(y1) + self.eta_line * domain.chord_at(y1), y1])
            d = p1 - p0
            L = float(np.linalg.norm(d))
            if L <= 1e-14:
                raise RuntimeError(f"degenerate force segment for panel {a}")
            self.segments[a] = (p0, p1)
            self.segment_lengths[a] = L
            # Density: centroid at the aerodynamic force point x_a.
            xa = force_points[a, :2]
            t_a = float(np.dot(xa - p0, d) / (L * L))
            off_line = float(np.linalg.norm(p0 + t_a * d - xa))
            if off_line > 1e-9 * max(L, 1.0):
                raise RuntimeError(f"force point of panel {a} is {off_line:.3e} m off its force line")
            if abs(t_a - 0.5) > centroid_tol + 1e-12:
                raise RuntimeError(
                    f"panel {a}: force point at t = {t_a:.4f} of its segment; an affine density with "
                    "this centroid would change sign (|t - 1/2| must be <= 1/6)")
            alpha = 12.0 * (t_a - 0.5)            # rho(t) = 1 + alpha (t - 1/2), int_0^1 rho = 1
            self.density_slope[a] = alpha

            lo = np.minimum(p0, p1) - 1e-12
            hi = np.maximum(p0, p1) + 1e-12
            cand = np.flatnonzero(np.all((cell_maxs >= lo) & (cell_mins <= hi), axis=1))
            intervals = []
            for c_pos in cand:
                tri = cell_tris[c_pos]
                b0 = _bary(p0, tri)
                b1 = _bary(p1, tri)
                if b0 is None:
                    continue
                slope = b1 - b0
                t_lo, t_hi, ok = 0.0, 1.0, True
                for lam0, dl in zip(b0, slope):
                    if abs(dl) <= 1e-14:
                        if lam0 < -1e-12:
                            ok = False
                            break
                    elif dl > 0.0:
                        t_lo = max(t_lo, -lam0 / dl)
                    else:
                        t_hi = min(t_hi, -lam0 / dl)
                if ok and t_hi - t_lo > 1e-13:
                    intervals.append((t_lo, t_hi, c_pos))
            if not intervals:
                raise RuntimeError(f"force segment of panel {a} meets no cell")
            brk = np.unique(np.clip(np.concatenate([[0.0, 1.0], [iv[0] for iv in intervals],
                                                    [iv[1] for iv in intervals]]), 0.0, 1.0))
            covered = 0.0
            for ta, tb in zip(brk[:-1], brk[1:]):
                if tb - ta <= 1e-13:
                    continue
                tm = 0.5 * (ta + tb)
                owner = next((iv for iv in intervals if iv[0] - 1e-12 <= tm <= iv[1] + 1e-12), None)
                if owner is None:
                    raise RuntimeError(f"force segment of panel {a}: t in [{ta:.6f}, {tb:.6f}] is in no cell")
                c_pos = owner[2]
                cell_index = cell_list[c_pos][0]
                cell = Cell(mesh, cell_index)
                coord_dofs = cell.get_vertex_coordinates()
                orient = cell.orientation()
                idx = cell_trace_index(cell_index)
                for tq, wq in zip(ta + (tb - ta) * _GL_T, (tb - ta) * _GL_W):
                    p = p0 + tq * d
                    phi = np.asarray(element.evaluate_basis_all(np.array(p, dtype=float), coord_dofs, orient),
                                     dtype=float)
                    rho = 1.0 + alpha * (tq - 0.5)
                    rows.extend(idx.tolist())
                    cols.extend([a] * len(idx))
                    vals.extend((wq * rho * phi).tolist())
                covered += tb - ta
                n_pieces += 1
            if abs(covered - 1.0) > 1e-10:
                raise RuntimeError(f"force segment of panel {a}: coverage {covered:.12f} != 1")

        self.W = csc_matrix((vals, (rows, cols)), shape=(n_trace, n_panels))
        self.W.sum_duplicates()
        self.force_points = force_points
        self.n_pieces = n_pieces
        self.stats = self._stats()

    # ------------------------------------------------------------------
    def apply(self, panel_forces):
        F = np.asarray(panel_forces, dtype=float).reshape(-1, 3)
        return np.asarray(self.W @ F)

    def transpose_apply(self, trace_values):
        """Line average of a trace field over each force segment (density-weighted)."""
        U = np.asarray(trace_values, dtype=float).reshape(-1, 3)
        return np.asarray(self.W.T @ U)

    def _stats(self):
        W = self.W.toarray() if self.W.shape[0] * self.W.shape[1] < 4e7 else None
        X = self.trace_coords
        xa = self.force_points[:, :2]
        if W is None:
            return {"n_trace": int(self.W.shape[0])}
        dx = X[:, 0:1] - xa[None, :, 0]
        dy = X[:, 1:2] - xa[None, :, 1]
        nz = W[W != 0.0]
        h = float(np.median(self.segment_lengths))
        c = float(self.domain.chord_at(0.0))
        return {
            "trace_degree": self.degree,
            "n_trace": int(W.shape[0]),
            "n_pieces": int(self.n_pieces),
            "max_partition_of_unity_error": float(np.max(np.abs(W.sum(axis=0) - 1.0))),
            "max_first_moment_residual_m": float(max(np.max(np.abs((W * dx).sum(axis=0))),
                                                     np.max(np.abs((W * dy).sum(axis=0))))),
            "max_abs_mixed_second_moment_m2": float(np.max(np.abs((W * dx * dy).sum(axis=0)))),
            "max_mixed_moment_over_ch": float(np.max(np.abs((W * dx * dy).sum(axis=0)))) / (c * h),
            "max_second_moment_x_over_c2": float(np.max((np.abs(W) * dx ** 2).sum(axis=0))) / c ** 2,
            "negative_weight_fraction": float(np.mean(nz < 0.0)) if nz.size else 0.0,
            "min_weight": float(nz.min()) if nz.size else 0.0,
            "max_abs_weight_sum": float(np.max(np.abs(W).sum(axis=0))),
            "max_density_slope": float(np.max(np.abs(self.density_slope))),
        }


def _bary(p, tri):
    a, b, c = tri
    v0, v1, v2 = b - a, c - a, p - a
    den = v0[0] * v1[1] - v1[0] * v0[1]
    if abs(den) < 1e-16:
        return None
    l2 = (v2[0] * v1[1] - v1[0] * v2[1]) / den
    l3 = (v0[0] * v2[1] - v2[0] * v0[1]) / den
    return np.array([1.0 - l2 - l3, l2, l3])


__all__ = ["LineLoadOperator", "TraceEvaluation", "p2_trace"]

"""Radial-basis-function interface transfer (audit F15).

The interpolant through the structural interface nodes x_j (j = 1..N) is

    s(x) = sum_j a_j phi(|x - x_j| / r) + b_0 + b_1 x + b_2 y,

with the compactly supported Wendland C2 kernel phi(q) = (1 - q)_+^4 (4 q + 1)
(positive definite in R^2 and R^3) and a linear polynomial tail. The
coefficients solve the symmetric saddle-point system

    [ Phi  P ] [a]   [u]
    [ P^T  0 ] [b] = [0],      Phi_ij = phi(|x_i - x_j| / r),  P = [1 x y],

so s interpolates the nodal values exactly and reproduces every affine field
exactly (hence every infinitesimal rigid motion of the planar plate). The
evaluation at target points x_a is a fixed linear map

    u(x_a) = H u,      H = [Phi_aj  P_a] A^{-1} [I; 0]   (n_targets x N),

which is assembled once (one sparse LU of A, one solve per target).

Force transfer is the transpose of the interpolation from the structural
nodes to the fluid force points: f_s = H^T F. Because H reproduces constants
and linear functions, sum_j f_j = sum_a F_a and sum_j x_j x f_j = sum_a x_a x F_a
(force and moment about any point are conserved exactly), and the virtual work
of the two sides agrees for any displacement represented through H.

The previous implementation (row-normalised Wendland weights, a Shepard
filter, no system solve, nearest-node fallback) is kept only as
``ShepardFilter`` for the work-conservation study's comparison; production uses
``RBFInterpolation``.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree


def wendland_c2(q):
    q = np.asarray(q, dtype=float)
    out = np.zeros_like(q)
    m = q < 1.0
    om = 1.0 - q[m]
    out[m] = om ** 4 * (4.0 * q[m] + 1.0)
    return out


class RBFInterpolation:
    """Wendland-C2 RBF interpolation with linear augmentation over fixed source nodes.

    Parameters
    ----------
    source_points : (N, d) array, d = 2 (planar plate) or 3
    radius : requested support radius [m]
    min_support_factor : the support is enlarged to at least this multiple of
        the node spacing h (the median distance from a node to its
        ``spacing_neighbors``-th nearest neighbour), so every target sees
        enough nodes for the interpolant to be meaningful on coarse meshes.
        The radius actually used is ``self.radius``.
    """

    def __init__(self, source_points, radius, min_support_factor=3.0, spacing_neighbors=4):
        pts = np.asarray(source_points, dtype=float)
        if pts.ndim != 2 or pts.shape[0] < pts.shape[1] + 2:
            raise ValueError("RBF interpolation needs at least d + 2 source points")
        self.dim = pts.shape[1]
        self.points = pts
        self.n = pts.shape[0]
        self.radius_requested = float(radius)
        if not np.isfinite(self.radius_requested) or self.radius_requested <= 0.0:
            raise ValueError("rbf_radius must be positive")
        tree = cKDTree(pts)
        k = int(min(spacing_neighbors + 1, self.n))
        d_nn, _ = tree.query(pts, k=k)
        # median over nodes: interior nodes give max(dx, dy) of a structured mesh
        self.node_spacing = float(np.median(d_nn[:, -1]))
        self.radius = max(self.radius_requested, float(min_support_factor) * self.node_spacing)
        self.tree = tree
        # Centre/scale the polynomial block for conditioning.
        self._shift = pts.mean(axis=0)
        self._scale = max(float(np.max(np.ptp(pts, axis=0))), 1.0e-300)

        Phi = self._kernel_matrix(pts, tree).tocsc()
        self.nnz_kernel = int(Phi.nnz)
        # Phi is symmetric positive definite (Wendland C2 in R^2): factorise it
        # alone and eliminate the polynomial block by its 3x3 Schur complement
        # S = P^T Phi^{-1} P (the bordered matrix factorises badly).
        self._lu = spla.splu(Phi, permc_spec="COLAMD", options=dict(SymmetricMode=True))
        P = self._poly(pts)
        self._Z = self._lu.solve(P)                     # Phi^{-1} P
        self._S = P.T @ self._Z
        self.n_poly = P.shape[1]

    def _poly(self, x):
        x = (np.asarray(x, dtype=float) - self._shift) / self._scale
        return np.column_stack((np.ones(x.shape[0]), x))

    def _kernel_matrix(self, targets, target_tree=None):
        targets = np.asarray(targets, dtype=float)
        if target_tree is None:
            target_tree = cKDTree(targets)
        lists = target_tree.query_ball_tree(self.tree, self.radius)
        counts = np.fromiter((len(l) for l in lists), dtype=np.int64, count=len(lists))
        rows = np.repeat(np.arange(len(lists)), counts)
        cols = np.fromiter((j for l in lists for j in l), dtype=np.int64, count=int(counts.sum()))
        q = np.linalg.norm(targets[rows] - self.points[cols], axis=1) / self.radius
        return sp.csr_matrix((wendland_c2(q), (rows, cols)), shape=(targets.shape[0], self.n))

    def evaluation_matrix(self, targets):
        """Dense H (n_targets x N): values at ``targets`` of the interpolant of nodal data."""
        targets = np.asarray(targets, dtype=float)[:, : self.dim]
        K = self._kernel_matrix(targets)                 # n_t x N
        Pt = self._poly(targets)
        # s(x_t) = K a + Pt b with a = Phi^{-1}(u - P b), b = S^{-1} Z^T u:
        # H = (Phi^{-1} K^T)^T - (K Z - Pt) S^{-1} Z^T.
        W = self._lu.solve(np.asarray(K.T.todense()))
        H = W.T - (K @ self._Z - Pt) @ np.linalg.solve(self._S, self._Z.T)
        return np.ascontiguousarray(H)


class RBFTransfer:
    """Conservative RBF force transfer, f_s = H^T F, with H the RBF interpolation
    from the structural nodes to the fluid force points (see module docstring).

    The constructor signature of the former Shepard-filter class is kept;
    ``n_neighbors`` is accepted for configuration compatibility and unused.
    ``A_diag`` (panel weights, ones in production) scales F as before.
    """

    def __init__(self, fluid_points, solid_points, radius, n_neighbors=24, A_diag=None,
                 interpolation=None):
        self.fluid_points = np.asarray(fluid_points, dtype=float)
        self.solid_points = np.asarray(solid_points, dtype=float)
        self.n_neighbors = int(n_neighbors)
        self.A_diag = (
            np.ones((self.fluid_points.shape[0],), dtype=float)
            if A_diag is None
            else np.asarray(A_diag, dtype=float).reshape(-1)
        )
        if self.A_diag.shape[0] != self.fluid_points.shape[0]:
            raise ValueError("A_diag length must match the number of fluid transfer stations")
        d = min(self.fluid_points.shape[1], self.solid_points.shape[1], 2)
        self.interpolation = interpolation or RBFInterpolation(self.solid_points[:, :d], radius)
        self.radius = self.interpolation.radius
        self.H = self.interpolation.evaluation_matrix(self.fluid_points[:, :d])
        # Legacy attributes of the Shepard filter (no neighbour lists any more).
        self.nbr_ids = None
        self.nbr_w = None
        # Column sums of H: the share of a uniform panel load per node (diagnostic only).
        self.S_lumped = self.H.T @ self.A_diag

    def apply(self, Fa):
        Fa = np.asarray(Fa, dtype=float).reshape(-1, 3) * self.A_diag[:, None]
        nodal = self.H.T @ Fa
        return None, nodal

    def interpolate(self, nodal_values):
        """Displacement at the fluid points: H u (the transpose of the force map)."""
        return self.H @ np.asarray(nodal_values, dtype=float).reshape(-1, 3)


class ShepardFilter:
    """The pre-F15 'RBF': row-normalised Wendland weights over the k nearest
    nodes (no system solve; reproduces constants only). Kept for the
    work-conservation study's comparison; not used by production."""

    def __init__(self, fluid_points, solid_points, radius, n_neighbors=24):
        self.nbr_ids, self.nbr_w = self.build_local_rbf_map(fluid_points, solid_points, radius, n_neighbors)
        self.n_solid = np.asarray(solid_points).shape[0]

    @staticmethod
    def build_local_rbf_map(fluid_points, solid_points, radius, n_neighbors=24):
        fluid_points = np.asarray(fluid_points, dtype=float)
        solid_points = np.asarray(solid_points, dtype=float)
        k = int(max(1, min(n_neighbors, solid_points.shape[0])))
        dists, idx = cKDTree(solid_points).query(fluid_points, k=k)
        if k == 1:
            dists = dists.reshape(-1, 1)
            idx = idx.reshape(-1, 1)
        w = wendland_c2(dists / float(radius))
        bad = np.sum(w, axis=1) <= 1.0e-16
        w[bad, :] = 0.0
        w[bad, 0] = 1.0
        w /= np.sum(w, axis=1, keepdims=True)
        return idx.astype(np.int64), w

    def matrix(self):
        n_f, k = self.nbr_ids.shape
        rows = np.repeat(np.arange(n_f), k)
        return sp.csr_matrix((self.nbr_w.ravel(), (rows, self.nbr_ids.ravel())), shape=(n_f, self.n_solid)).toarray()


__all__ = ["RBFInterpolation", "RBFTransfer", "ShepardFilter", "wendland_c2"]

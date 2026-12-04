"""Finite-rotation utilities for the geometrically exact Reissner--Mindlin plate.

Convention (studies/finite_rotations/DESIGN.md)
-----------------------------------------------
The plate state keeps the two rotation unknowns ``theta = (theta_x, theta_y)``
of the small-rotation model, whose linearised director is d = (-theta_x,
-theta_y, 1) (paper Eq. 16: u = u0 - z theta).  The finite-rotation director is
the exponential map of the in-plane rotation vector

    omega(theta) = (theta_y, -theta_x, 0),          phi = |omega| = |theta|,
    d(theta) = exp(skew(omega)) e3 = cos(phi) e3 + sinc(phi) omega x e3
             = (-sinc(phi) theta_x, -sinc(phi) theta_y, cos(phi)),

an exactly unit vector for every theta (no re-normalisation, no averaging of
directors).  It reduces to the small-rotation director at first order.  The
rotation vector is a total-Lagrangian field interpolated in P2; the map is
one-to-one for |theta| < pi.  There is no drilling rotation (a plate director
has two degrees of freedom).

Small-angle safety: every function of phi is written in x = phi^2 with a Taylor
series below ``SERIES_X`` (truncation error < 1e-13 relative), so values and all
derivatives are smooth at theta = 0.
"""

from __future__ import annotations

import numpy as np

SERIES_X = 1.0e-2   # use the series for phi^2 below this


# ---------------------------------------------------------------- numpy versions
def skew(v):
    v = np.asarray(v, dtype=float)
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def unskew(S):
    return np.array([S[2, 1] - S[1, 2], S[0, 2] - S[2, 0], S[1, 0] - S[0, 1]]) * 0.5


def _sinc_x(x):
    """sin(sqrt(x)) / sqrt(x)."""
    if x < SERIES_X:
        return 1.0 - x / 6.0 + x ** 2 / 120.0 - x ** 3 / 5040.0 + x ** 4 / 362880.0
    r = np.sqrt(x)
    return np.sin(r) / r


def _cosc_x(x):
    """(1 - cos(sqrt(x))) / x."""
    if x < SERIES_X:
        return 0.5 - x / 24.0 + x ** 2 / 720.0 - x ** 3 / 40320.0 + x ** 4 / 3628800.0
    return (1.0 - np.cos(np.sqrt(x))) / x


def expm_so3(omega):
    """Rodrigues: exp(skew(omega)), safe at omega = 0."""
    omega = np.asarray(omega, dtype=float)
    x = float(omega @ omega)
    K = skew(omega)
    return np.eye(3) + _sinc_x(x) * K + _cosc_x(x) * (K @ K)


def logm_so3(R):
    """Rotation vector of R (|omega| <= pi); safe near 0 and near pi."""
    R = np.asarray(R, dtype=float)
    c = np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0)
    phi = float(np.arccos(c))
    if phi < 1e-6:
        # R - R^T = 2 sinc(phi) K, so omega = unskew(R - R^T) / (2 sinc(phi))
        w = 0.5 * unskew(R - R.T)
        return w * (1.0 + phi ** 2 / 6.0)
    if np.pi - phi < 1e-6:
        # near pi: R ~ 2 n n^T - I
        B = 0.5 * (R + np.eye(3))
        k = int(np.argmax(np.diag(B)))
        n = B[:, k] / np.sqrt(max(B[k, k], 1e-300))
        n /= np.linalg.norm(n)
        return phi * n
    return phi / (2.0 * np.sin(phi)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def omega_of_theta(theta):
    th = np.asarray(theta, dtype=float)
    return np.array([th[1], -th[0], 0.0])


def director(theta):
    """Unit director of the plate rotation unknowns theta = (theta_x, theta_y)."""
    th = np.asarray(theta, dtype=float)
    x = float(th @ th)
    s = _sinc_x(x)
    return np.array([-s * th[0], -s * th[1], np.cos(np.sqrt(x))])


def theta_of_director(d):
    """Inverse of ``director`` for d . e3 > -1 (|theta| < pi)."""
    d = np.asarray(d, dtype=float)
    d = d / np.linalg.norm(d)
    rxy = np.hypot(d[0], d[1])
    phi = np.arctan2(rxy, d[2])
    if rxy < 1e-14:
        return np.zeros(2)
    return -phi / rxy * np.array([d[0], d[1]])


def theta_of_rotation(Q):
    """theta whose director is Q e3 (the drilling part of Q is not representable)."""
    return theta_of_director(np.asarray(Q, dtype=float)[:, 2])


# ------------------------------------------------------------------ UFL versions
def ufl_sinc_x(x):
    from ufl import conditional, lt, sin, sqrt
    ser = 1.0 - x / 6.0 + x ** 2 / 120.0 - x ** 3 / 5040.0 + x ** 4 / 362880.0
    return conditional(lt(x, SERIES_X), ser, sin(sqrt(x)) / sqrt(x))


def ufl_cos_x(x):
    from ufl import conditional, cos, lt, sqrt
    ser = 1.0 - x / 2.0 + x ** 2 / 24.0 - x ** 3 / 720.0 + x ** 4 / 40320.0
    return conditional(lt(x, SERIES_X), ser, cos(sqrt(x)))


def ufl_director(theta):
    """UFL director d(theta) for a 2-vector UFL expression (or ``variable``)."""
    from ufl import as_vector, dot
    x = dot(theta, theta)
    s = ufl_sinc_x(x)
    return as_vector((-s * theta[0], -s * theta[1], ufl_cos_x(x)))


def ufl_director_derivatives(theta):
    """(d, J, Hv) with J = dd/dtheta (3x2) and Hv(v) = d/dtheta (J v) . v (second variation).

    J and the Hessian are formed by UFL differentiation of the same closed-form
    director (including the small-angle series), so they are consistent with d.
    """
    from ufl import diff, variable
    tv = variable(theta)
    d = ufl_director(tv)
    J = diff(d, tv)

    def hess_vv(v):
        return diff(J * v, tv) * v
    return d, J, hess_vv


__all__ = [
    "skew", "unskew", "expm_so3", "logm_so3", "omega_of_theta", "director", "theta_of_director",
    "theta_of_rotation", "ufl_director", "ufl_director_derivatives", "SERIES_X",
]

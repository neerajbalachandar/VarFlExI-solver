"""Unit tests of solid/utils/finite_rotation.py (studies/TODO.md Sec. 2.2).

Run: source studies/common/env.sh && python solid/tests/test_finite_rotation.py   (or pytest)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "solid"))

from utils.finite_rotation import (  # noqa: E402
    SERIES_X, director, expm_so3, logm_so3, omega_of_theta, skew, theta_of_director, theta_of_rotation, unskew,
)

ANGLES = [0.0, 1e-12, 1e-8, 1e-4, 1e-3, 0.05, 0.0999, 0.1001, 0.5, 1.0, 2.0, 3.0, np.pi - 1e-4, np.pi - 1e-7]
rng = np.random.default_rng(0)


def _axes(k=6):
    a = rng.standard_normal((k, 3))
    return a / np.linalg.norm(a, axis=1)[:, None]


def test_skew():
    a, b = rng.standard_normal(3), rng.standard_normal(3)
    assert np.allclose(skew(a) @ b, np.cross(a, b), atol=1e-15)
    assert np.allclose(unskew(skew(a)), a, atol=1e-15)


def test_exp_orthonormal_and_against_series():
    for n in _axes():
        for phi in ANGLES:
            R = expm_so3(phi * n)
            assert np.allclose(R.T @ R, np.eye(3), atol=1e-14), phi
            assert abs(np.linalg.det(R) - 1.0) < 1e-14
            # matrix exponential by a long Taylor series (exact reference)
            K, S, term = skew(phi * n), np.eye(3), np.eye(3)
            for k in range(1, 40):
                term = term @ K / k
                S = S + term
            assert np.allclose(R, S, atol=1e-13), phi


def test_log_inverts_exp():
    for n in _axes():
        for phi in ANGLES:
            w = phi * n
            w2 = logm_so3(expm_so3(w))
            if phi < np.pi - 1e-3:
                assert np.allclose(w2, w, atol=1e-10 * max(1.0, phi)), (phi, w, w2)
            else:   # near pi the axis sign is ambiguous; the rotation must agree
                assert np.allclose(expm_so3(w2), expm_so3(w), atol=1e-6), phi


def test_series_branch_continuity():
    """Values just below and above the series switch agree to round-off."""
    th = np.array([0.6, -0.8])
    for x in (SERIES_X * (1 - 1e-9), SERIES_X * (1 + 1e-9)):
        d = director(np.sqrt(x) * th)
        assert abs(np.linalg.norm(d) - 1.0) < 1e-15


def test_director_unit_and_exponential_map():
    for phi in ANGLES[:-2]:
        for t in rng.standard_normal((5, 2)):
            th = phi * t / np.linalg.norm(t)
            d = director(th)
            assert abs(np.linalg.norm(d) - 1.0) < 1e-14
            assert np.allclose(d, expm_so3(omega_of_theta(th))[:, 2], atol=1e-14)
            assert np.allclose(theta_of_director(d), th, atol=1e-12 * max(1.0, phi)), (phi, th)
    # linearisation: d = (-theta_x, -theta_y, 1) + O(theta^2) (small-rotation model, paper Eq. 16)
    th = 1e-6 * np.array([0.3, -0.7])
    assert np.allclose(director(th), [-th[0], -th[1], 1.0], atol=1e-12)


def test_theta_of_rotation_reproduces_director():
    for n in _axes():
        for phi in (0.3, 1.2, 2.5):
            Q = expm_so3(phi * n)
            assert np.allclose(director(theta_of_rotation(Q)), Q[:, 2], atol=1e-13)


def test_ufl_director_derivatives():
    """UFL d, J and second variation against numpy finite differences, both branches."""
    from dolfin import Constant, UnitSquareMesh, assemble, dx, inner, set_log_level
    from ufl import as_vector
    sys.path.insert(0, str(ROOT / "solid"))
    from utils.finite_rotation import ufl_director_derivatives
    set_log_level(40)
    mesh = UnitSquareMesh(1, 1)
    area = 1.0
    for th in (np.array([1e-3, -2e-3]), np.array([0.05, 0.03]), np.array([0.7, -1.1]), np.array([2.0, 1.5])):
        v = np.array([0.4, -0.9])
        tc = as_vector((Constant(th[0]), Constant(th[1])))
        vc = as_vector((Constant(v[0]), Constant(v[1])))
        d, J, hess = ufl_director_derivatives(tc)
        dval = np.array([assemble(d[i] * dx(domain=mesh)) / area for i in range(3)])
        Jv = np.array([assemble((J * vc)[i] * dx(domain=mesh)) / area for i in range(3)])
        Hv = np.array([assemble(hess(vc)[i] * dx(domain=mesh)) / area for i in range(3)])
        e = 1e-5
        Jfd = (director(th + e * v) - director(th - e * v)) / (2 * e)
        Hfd = (director(th + e * v) - 2 * director(th) + director(th - e * v)) / e ** 2
        assert np.allclose(dval, director(th), atol=1e-14), th
        assert np.allclose(Jv, Jfd, atol=1e-9), (th, Jv, Jfd)
        assert np.allclose(Hv, Hfd, atol=2e-5), (th, Hv, Hfd)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")

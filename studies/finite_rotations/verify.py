#!/usr/bin/env python3
"""Verification gate of the finite-rotation plate (studies/TODO.md Sec. 2.3).

Subcommands (each writes results/<name>.csv/json; `all` runs everything):

  patch        rigid finite rotations about x, y, z and a skew axis (0.5, 1.5, 3.0 rad):
               strains, internal force and strain energy must vanish (finite model);
               the small-rotation model is evaluated alongside for contrast.
  objectivity  (a) energy invariance: superpose a finite rigid rotation on a deformed
               plate, compare the strain energy (converges with h; exact in the
               continuum); (b) body-frame response: solve a large-deflection cantilever
               in the reference frame and in a rotated frame (rotated clamp and load),
               compare the tip motion in the body frame.
  rollup       cantilever under a tip moment, rolled into a full circle (Sze, Liu & Lo
               2004, "cantilever subjected to end moment": L 12, b 1, h 0.1, E 1.2e6,
               nu 0). Analytic constant-curvature reference R = EI / M.
  cantilever   cantilever under an end shear force (Sze et al. 2004: L 10, b 1, h 0.1,
               E 1.2e6, nu 0, P_max 4). Reference: the Euler elastica solved to 1e-10
               (independent of the plate code). Load-deflection curve, tip rotation.
  mms_spatial  static manufactured solution with rotations up to ~1.3 rad: L2 / H1
               orders under mesh refinement (expected 3 / 2 for P2).
  mms_temporal dynamic manufactured solution exactly representable in P2 (so only the
               time error remains), director rotary inertia, production generalized-alpha
               pair (rho_inf 0.9): expected order 2.
  newton       Taylor test of the consistent tangent (slope 2) and Newton residual
               histories (quadratic convergence) under finite rotation.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "solid"))
OUT = HERE / "results" / "verify"   # the coupled runs go to results/<set>/<case>/

from dolfin import (  # noqa: E402
    Constant, DirichletBC, Expression, Function, Measure, MeshFunction, SpatialCoordinate, TestFunction,
    UserExpression, as_vector, assemble, assemble_system, derivative, dot, grad, inner, interpolate, near,
    parameters as dolfin_parameters, set_log_level, solve, split, CompiledSubDomain,
)
from utils import ReissnerMindlinModel, SolidDomain  # noqa: E402
from utils.finite_rotation import director, expm_so3, theta_of_director, theta_of_rotation  # noqa: E402
from utils.generalized_alpha_coefficients import parameters_from_spectral_radius  # noqa: E402

set_log_level(40)
dolfin_parameters["form_compiler"]["cpp_optimize"] = True
QD = 6


def make(L, b, h, nx, ny, E, nu, rot, rho=1.0, dt=1e-3, rinf=0.9):
    dom = SolidDomain(span=L, root_chord=b, tip_chord=b, thickness_ratio=h / b, leading_edge_sweep=0.0,
                      nx=nx, ny=ny, n_span_comm=1, span_sampling_mode="midpoint")
    am, af = parameters_from_spectral_radius(rinf)
    m = ReissnerMindlinModel(domain=dom, E=E, nu=nu, rho_s=rho, eta_m=0.0, eta_k=0.0, kappa_shear=5.0 / 6.0,
                             dt=Constant(dt), alpha_m=am, alpha_f=af, rotation_model=rot,
                             quadrature_degree=QD)
    return dom, m


def tip_measure(dom):
    L = dom.span
    mf = MeshFunction("size_t", dom.mesh, 1, 0)
    CompiledSubDomain("near(x[1], L) && on_boundary", L=L).mark(mf, 1)
    return Measure("ds", domain=dom.mesh, subdomain_data=mf)(1)


def homogeneous(bcs):
    out = []
    for bc in bcs:
        h = DirichletBC(bc)
        h.homogenize()
        out.append(h)
    return out


def newton(model, R, bcs_h, maxit=60, rtol=1e-9, line_search=True):
    """Newton with the consistent UFL tangent.

    Convergence: |R| <= rtol |R_0|, or the residual has dropped by 1e-6 and stagnates at
    the round-off floor (|R_k| > 0.5 |R_{k-1}|).  Safeguard: a full step is accepted
    unless it makes the residual non-finite or 1e6 times larger, in which case it is
    halved (the transient residual growth of the first step of a large-deflection
    increment is normal and must not be cut).  Returns (converged, residual history).
    """
    Jf = derivative(R, model.q, model.dq_trial)
    hist = []
    dq = Function(model.V)

    def rnorm():
        b = assemble(-R)
        for bc in bcs_h:
            bc.apply(b)
        return b.norm("l2")
    for _ in range(maxit):
        A, bvec = assemble_system(Jf, -R, bcs_h)
        r = bvec.norm("l2")
        hist.append(r)
        if len(hist) > 1 and (r <= rtol * hist[0] or (r <= 1e-6 * hist[0] and r > 0.5 * hist[-2])):
            return True, hist
        if not np.isfinite(r):
            return False, hist
        solve(A, dq.vector(), bvec, "mumps")
        q0 = model.q.vector().copy()
        step = 1.0
        while True:
            model.q.vector()[:] = q0
            model.q.vector().axpy(step, dq.vector())
            if not line_search or step < 1.0 / 64:
                break
            rn = rnorm()
            if np.isfinite(rn) and rn <= 1e6 * r:
                break
            step *= 0.5
    return False, hist


def point_value(f, x, y):
    from dolfin import Point
    return np.array(f(Point(float(x), float(y))))


def l2(e, dxq):
    return math.sqrt(max(assemble(inner(e, e) * dxq), 0.0))


# ------------------------------------------------------------------ patch tests
def run_patch():
    rows = []
    axes = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1], "skew": list(np.ones(3) / np.sqrt(3))}
    for rot in ("finite", "small"):
        dom, m = make(1.0, 1.0, 0.05, 4, 4, 1.0e5, 0.3, rot)
        dxq = m.dx
        area = 1.0
        for an, ax in axes.items():
            for ang in (0.5, 1.5, 3.0):
                Q = expm_so3(ang * np.asarray(ax, float))
                th = theta_of_rotation(Q)
                A = Q - np.eye(3)
                e = Expression(
                    ("A00*x[0]+A01*x[1]", "A10*x[0]+A11*x[1]", "A20*x[0]+A21*x[1]", "t0", "t1"), degree=1,
                    A00=A[0, 0], A01=A[0, 1], A10=A[1, 0], A11=A[1, 1], A20=A[2, 0], A21=A[2, 1], t0=th[0], t1=th[1])
                m.q.assign(interpolate(e, m.V))
                if rot == "finite":
                    E, kap, gam, *_ = m.finite_strains(m.q)
                else:
                    u, w, t = split(m.q)
                    E, kap, gam = m.nonlinear_membrane_strain(u, w), m.curvature(t), m.shear_strain(t, w)
                energy = assemble(m.strain_energy_density(m.q) * dxq)
                Rint = assemble(m.internal_work(m.q, m.q_test))
                for bc in homogeneous(m.bcs):   # reactions at the clamp are not internal-force errors
                    bc.apply(Rint)
                rows.append({"rotation_model": rot, "axis": an, "angle_rad": ang,
                             "E_rms": l2(E, dxq) / area, "kappa_rms_times_c": l2(kap, dxq), "gamma_rms": l2(gam, dxq),
                             "strain_energy_over_Eh": energy / (1.0e5 * 0.05),
                             "internal_force_linf_over_Eh": Rint.norm("linf") / (1.0e5 * 0.05)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "patch.csv", index=False)
    fin = df[df.rotation_model == "finite"]
    print(df.to_string(float_format=lambda v: f"{v:.2e}"))
    return {"finite_max_strain": float(fin[["E_rms", "kappa_rms_times_c", "gamma_rms"]].max().max()),
            "finite_max_energy": float(fin.strain_energy_over_Eh.max()),
            "finite_max_force": float(fin.internal_force_linf_over_Eh.max()),
            "small_min_strain_nonzero": float(df[(df.rotation_model == "small") & (df.axis != "z")][["E_rms", "gamma_rms"]].max(axis=1).min())}


# ------------------------------------------------------------------ objectivity
class RotatedState(UserExpression):
    """q' of q0 under a superposed rigid rotation Q: u' = Q(X + u0) - X, d' = Q d(theta0)."""

    def __init__(self, q0, Q, **kw):
        super().__init__(**kw)
        self.q0, self.Q = q0, Q

    def eval(self, v, x):
        from dolfin import Point
        q = np.array(self.q0(Point(x[0], x[1])))
        X = np.array([x[0], x[1], 0.0])
        up = self.Q @ (X + q[:3]) - X
        tp = theta_of_director(self.Q @ director(q[3:5]))
        v[:] = [up[0], up[1], up[2], tp[0], tp[1]]

    def value_shape(self):
        return (5,)


def run_objectivity():
    Q = expm_so3(1.0 * np.ones(3) / np.sqrt(3))
    q0e = Expression(("0.05*x[0]*x[1]", "0.03*x[1]*x[1]", "0.3*x[1]*x[1] + 0.1*x[0]*x[1]",
                      "0.2*x[0]*x[1]", "0.6*x[1]*x[1]"), degree=2)
    rows = []
    for rot in ("finite", "small"):
        for n in (4, 8, 16, 32):
            dom, m = make(1.0, 1.0, 0.05, n, n, 1.0e5, 0.3, rot)
            q0 = interpolate(q0e, m.V)
            q0.set_allow_extrapolation(True)
            P0 = assemble(m.strain_energy_density(q0) * m.dx)
            qr = interpolate(RotatedState(q0, Q, degree=2), m.V)
            P1 = assemble(m.strain_energy_density(qr) * m.dx)
            rows.append({"rotation_model": rot, "n": n, "energy_reference": P0, "energy_rotated": P1,
                         "relative_change": abs(P1 - P0) / abs(P0)})
            print(rows[-1])
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "objectivity_energy.csv", index=False)

    # (b) body-frame response of a cantilever under a tip load, reference vs rotated frame
    L, b, h, E = 1.0, 0.2, 0.02, 1.0e5
    P = 4.0e-2   # gives a tip rotation of ~0.9 rad
    Qb = expm_so3(0.8 * np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8]))
    thQ = theta_of_rotation(Qb)
    A = Qb - np.eye(3)
    rows_b = []
    for ny in (16, 32, 64):
        res = {}
        for frame in ("reference", "rotated"):
            dom, m = make(L, b, h, 2, ny, E, 0.0, "finite")
            left = CompiledSubDomain("near(x[1], 0.0) && on_boundary")
            if frame == "reference":
                bcs = m.bcs
                load = np.array([0.0, 0.0, P / b])
            else:
                ub = Expression(("A00*x[0]", "A10*x[0]"), degree=1, A00=A[0, 0], A10=A[1, 0])   # X = (x, 0, 0) on the root
                wb = Expression("A20*x[0]", degree=1, A20=A[2, 0])
                bcs = [DirichletBC(m.V.sub(0), ub, left), DirichletBC(m.V.sub(1), wb, left),
                       DirichletBC(m.V.sub(2), Constant(tuple(thQ)), left)]
                load = Qb @ np.array([0.0, 0.0, P / b])
                # start from the rigidly rotated flat plate (u = (Q - I) X, theta = theta(Q)),
                # which the element represents exactly; starting from the flat plate with only
                # the root rotated is a kinked state from which Newton can reach another branch.
                m.q.assign(interpolate(Expression(("A00*x[0]+A01*x[1]", "A10*x[0]+A11*x[1]", "A20*x[0]+A21*x[1]",
                                                   "t0", "t1"), degree=1, A00=A[0, 0], A01=A[0, 1], A10=A[1, 0],
                                                  A11=A[1, 1], A20=A[2, 0], A21=A[2, 1], t0=thQ[0], t1=thQ[1]), m.V))
            for bc in bcs:
                bc.apply(m.q.vector())
            bh = homogeneous(bcs)
            ds_tip = tip_measure(dom)
            u, w, _ = split(m.q_test)
            lam = Constant(0.0)
            ext = lam * dot(Constant(tuple(load)), as_vector((u[0], u[1], w))) * ds_tip
            R = m.internal_work(m.q, m.q_test) - ext
            ok = True
            for s in np.linspace(0.1, 1.0, 10):
                lam.assign(s)
                conv, _ = newton(m, R, bh)
                ok = ok and conv
            qt = point_value(m.q, b / 2, L)
            X = np.array([b / 2, L, 0.0])
            if frame == "reference":
                res["u"] = qt[:3]; res["d"] = director(qt[3:5])
            else:
                res["u_body"] = Qb.T @ (X + qt[:3]) - X
                res["d_body"] = Qb.T @ director(qt[3:5])
            res[f"converged_{frame}"] = ok
        du = np.linalg.norm(res["u_body"] - res["u"]) / np.linalg.norm(res["u"])
        dd = np.linalg.norm(res["d_body"] - res["d"])
        rows_b.append({"ny": ny, "tip_w_reference": res["u"][2], "tip_rotation_rad": float(np.arccos(np.clip(res["d"][2], -1, 1))),
                       "rel_tip_displacement_difference": du, "director_difference": dd,
                       "converged": bool(res["converged_reference"] and res["converged_rotated"])})
        print(rows_b[-1])
    pd.DataFrame(rows_b).to_csv(OUT / "objectivity_body_frame.csv", index=False)
    fin = df[df.rotation_model == "finite"].sort_values("n")
    p = np.log(fin.relative_change.values[:-1] / fin.relative_change.values[1:]) / np.log(2.0)
    return {"energy_relative_change_finest": float(fin.relative_change.iloc[-1]), "energy_change_orders": p.tolist(),
            "small_energy_relative_change": float(df[df.rotation_model == "small"].relative_change.iloc[-1]),
            "body_frame": rows_b}


# ------------------------------------------------------------------ roll-up
def run_rollup():
    L, b, h, E = 12.0, 1.0, 0.1, 1.2e6
    EI = E * b * h ** 3 / 12.0
    Mmax = 2.0 * math.pi * EI / L
    rows = []
    for rot, meshes in (("finite", (12, 24, 48)), ("small", (24,))):
        for ny in meshes:
            dom, m = make(L, b, h, 1, ny, E, 0.0, rot)
            bh = homogeneous(m.bcs)
            ds_tip = tip_measure(dom)
            _, _, dth = split(m.q_test)
            lam = Constant(0.0)
            ext = lam * Constant(Mmax / b) * dth[1] * ds_tip
            R = m.internal_work(m.q, m.q_test) - ext
            nsteps = 40
            for k in range(1, nsteps + 1):
                lam.assign(k / nsteps)
                conv, hist = newton(m, R, bh, maxit=60)
                M = k / nsteps * Mmax
                Rr = EI / M
                ex = (Rr * math.sin(L / Rr) - L, Rr * (1.0 - math.cos(L / Rr)), L / Rr)
                qt = point_value(m.q, b / 2, L)
                rows.append({"rotation_model": rot, "ny": ny, "M_over_Mmax": k / nsteps, "converged": conv,
                             "newton_iterations": len(hist) - 1,
                             "tip_v": qt[1], "tip_w": qt[2], "tip_rotation": float(np.arctan2(-director(qt[3:5])[1], director(qt[3:5])[2])) % (2 * math.pi),
                             "exact_v": ex[0], "exact_w": ex[1], "exact_rotation": ex[2] % (2 * math.pi),
                             "err_tip_position_over_L": math.hypot(qt[1] - ex[0], qt[2] - ex[1]) / L})
                if not conv:
                    print(f"[rollup {rot} ny={ny}] Newton failed at M/Mmax={k / nsteps:.3f}")
                    break
            print(f"[rollup {rot} ny={ny}] last: {rows[-1]}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rollup.csv", index=False)
    fin = df[(df.rotation_model == "finite") & (df.M_over_Mmax.isin([0.5, 1.0]))]
    out = {}
    for frac in (0.5, 1.0):
        s = fin[fin.M_over_Mmax == frac].sort_values("ny")
        e = s.err_tip_position_over_L.values
        out[f"M{frac}"] = {"ny": s.ny.tolist(), "error_over_L": e.tolist(),
                           "orders": (np.log(e[:-1] / e[1:]) / np.log(2.0)).tolist()}
    sm = df[df.rotation_model == "small"]
    out["small_model_last"] = sm.iloc[-1].to_dict() if len(sm) else None
    return out


# ------------------------------------------------------------------ elastica / cantilever
def elastica(L, EI, P, n=4001):
    """Inextensible, shear-rigid cantilever under a dead tip force P (+z): EI theta'' = -P cos(theta)."""
    from scipy.integrate import cumulative_trapezoid, solve_bvp
    s = np.linspace(0.0, L, n)

    def f(sv, y):
        return np.vstack((y[1], -P / EI * np.cos(y[0])))

    def bc(ya, yb):
        return np.array([ya[0], yb[1]])
    y0 = np.zeros((2, n))
    sol = solve_bvp(f, bc, s, y0, tol=1e-12, max_nodes=200000)
    th = sol.sol(s)[0]
    y = cumulative_trapezoid(np.cos(th), s, initial=0.0)
    z = cumulative_trapezoid(np.sin(th), s, initial=0.0)
    return {"u_tip": y[-1] - L, "w_tip": z[-1], "theta_tip": th[-1], "success": bool(sol.success)}


def run_cantilever():
    L, b, h, E = 10.0, 1.0, 0.1, 1.2e6
    EI = E * b * h ** 3 / 12.0
    Pmax = 4.0
    fracs = np.linspace(0.05, 1.0, 20)
    ref = {f: elastica(L, EI, f * Pmax) for f in fracs}
    rows = []
    for rot, meshes in (("finite", (10, 20, 40, 80)), ("small", (40,))):
        for ny in meshes:
            dom, m = make(L, b, h, 1, ny, E, 0.0, rot)
            bh = homogeneous(m.bcs)
            ds_tip = tip_measure(dom)
            _, dw, _ = split(m.q_test)
            lam = Constant(0.0)
            R = m.internal_work(m.q, m.q_test) - lam * Constant(Pmax / b) * dw * ds_tip
            for f in fracs:
                lam.assign(f)
                conv, hist = newton(m, R, bh, maxit=60)
                qt = point_value(m.q, b / 2, L)
                d = director(qt[3:5])
                r = ref[f]
                rows.append({"rotation_model": rot, "ny": ny, "P_over_Pmax": f, "converged": conv,
                             "newton_iterations": len(hist) - 1, "tip_u": qt[1], "tip_w": qt[2],
                             "tip_rotation": float(np.arctan2(-d[1], d[2])),
                             "elastica_u": r["u_tip"], "elastica_w": r["w_tip"], "elastica_rotation": r["theta_tip"],
                             "rel_err_w": abs(qt[2] - r["w_tip"]) / abs(r["w_tip"]),
                             "rel_err_u": abs(qt[1] - r["u_tip"]) / abs(r["u_tip"])})
                if not conv:
                    print(f"[cantilever {rot} ny={ny}] Newton failed at P/Pmax={f:.2f}")
                    break
            print(f"[cantilever {rot} ny={ny}] P=Pmax: {rows[-1]}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cantilever.csv", index=False)
    fin = df[(df.rotation_model == "finite") & np.isclose(df.P_over_Pmax, 1.0)].sort_values("ny")
    return {"elastica_at_Pmax": ref[fracs[-1]], "finite_at_Pmax": fin[["ny", "tip_u", "tip_w", "tip_rotation", "rel_err_w", "rel_err_u"]].to_dict(orient="records"),
            "small_at_Pmax": df[(df.rotation_model == "small")].iloc[-1].to_dict()}


# ------------------------------------------------------------------ MMS (spatial)
MMS_H = 0.1          # plate thickness (L = b = 1): moderately thin, h/L = 0.1
MMS_STEPS = (0.25, 0.5, 0.75, 1.0)


def exact_fields(xs, lam=1.0):
    """Manufactured large-rotation state: an exact inextensional roll of curvature
    k = 1.2 lam (tip rotation 1.2 rad at lam = 1) plus smooth perturbations that excite
    membrane, twist and transverse-shear strains. Every field vanishes at the root y = 0.

    The in-plane perturbation is tensile (u_x = 0.01 lam x y^2).  A compressive one
    (e.g. 0.02 y^2 cos(pi x), membrane strain -6 %, ~100x the plate buckling load) makes
    the manufactured equilibrium unstable: the tangent at the exact state has a negative
    eigenvalue for lam >= 0.2 and no Newton globalisation reaches it.  The tangent along
    this path is positive definite (lowest eigenvalue 0.13 -> 0.53, n = 6)."""
    x, y = xs[0], xs[1]
    from ufl import cos, pi, sin
    k = 1.2 * lam
    return (as_vector((lam * 0.01 * x * y ** 2, sin(k * y) / k - y)),
            (1.0 - cos(k * y)) / k + lam * 0.05 * y ** 2 * x,
            as_vector((lam * 0.2 * y ** 2 * sin(pi * x), k * y + lam * 0.1 * y ** 2 * x)))


def run_mms_spatial():
    rows = []
    for n in (4, 8, 16, 32):
        dom, m = make(1.0, 1.0, MMS_H, n, n, 1.0e5, 0.3, "finite")
        xs = SpatialCoordinate(dom.mesh)
        bh = homogeneous(m.bcs)
        ok = True
        t0 = time.time()
        for lam in MMS_STEPS:
            qs = exact_fields(xs, lam)
            R = m.internal_work(m.q, m.q_test) - m.internal_work(qs, m.q_test)
            conv, hist = newton(m, R, bh, maxit=60)
            ok = ok and conv
        qs = exact_fields(xs, 1.0)
        u, w, t = split(m.q)
        dxh = Measure("dx", domain=dom.mesh, metadata={"quadrature_degree": 8})
        rec = {"n": n, "h": 1.0 / n, "converged": ok, "wall_s": time.time() - t0,
               "e_u_L2": l2(u - qs[0], dxh) / l2(qs[0], dxh), "e_w_L2": l2(w - qs[1], dxh) / l2(qs[1], dxh),
               "e_theta_L2": l2(t - qs[2], dxh) / l2(qs[2], dxh),
               "e_w_H1": l2(grad(w - qs[1]), dxh) / l2(grad(qs[1]), dxh),
               "e_theta_H1": l2(grad(t - qs[2]), dxh) / l2(grad(qs[2]), dxh),
               "max_rotation_rad": float(np.hypot(1.3, 0.2))}
        rows.append(rec)
        print(rec)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "mms_spatial.csv", index=False)
    out = {}
    for k in ("e_u_L2", "e_w_L2", "e_theta_L2", "e_w_H1", "e_theta_H1"):
        e = df[k].values
        out[k] = {"errors": e.tolist(), "orders": (np.log(e[:-1] / e[1:]) / np.log(2.0)).tolist()}
    return out


# ------------------------------------------------------------------ MMS (temporal)
def run_mms_temporal():
    om, T = 10.0, 0.3
    am, af = parameters_from_spectral_radius(0.9)
    rows = []
    for dt in (0.02, 0.01, 0.005, 0.0025, 0.00125, 0.000625):
        dom, m = make(1.0, 1.0, 0.05, 4, 4, 1.0e5, 0.3, "finite", rho=1.0, dt=dt)
        xs = SpatialCoordinate(dom.mesh)
        x, y = xs[0], xs[1]
        qhat = (as_vector((0.02 * y ** 2, 0.01 * x * y)), 0.3 * y ** 2, as_vector((0.2 * x * y, 0.6 * y ** 2)))
        S, S1, S2 = Constant(0.0), Constant(0.0), Constant(0.0)
        qs = tuple(S * f for f in qhat)
        vs = tuple(S1 * f for f in qhat)
        as_ = tuple(S2 * f for f in qhat)
        src = m.inertia_form(qs, vs, as_, m.q_test) + m.internal_work(qs, m.q_test)
        R = m.residual - src
        bh = homogeneous(m.bcs)
        # exact initial state: q = v = 0, a = qhat * omega^2
        a0 = Expression(("0.02*x[1]*x[1]*w2", "0.01*x[0]*x[1]*w2", "0.3*x[1]*x[1]*w2", "0.2*x[0]*x[1]*w2",
                         "0.6*x[1]*x[1]*w2"), degree=2, w2=om ** 2)
        m.a_old.assign(interpolate(a0, m.V))
        nsteps = int(round(T / dt))
        ok = True
        for k in range(nsteps):
            ts = (k + 1 - af) * dt     # stage time t_n + (1 - alpha_f) dt
            S.assign(1.0 - math.cos(om * ts)); S1.assign(om * math.sin(om * ts)); S2.assign(om ** 2 * math.cos(om * ts))
            m.q.assign(m.q_old)
            conv, _ = newton(m, R, bh, maxit=30, rtol=1e-11)
            ok = ok and conv
            m.update_fields()
        S.assign(1.0 - math.cos(om * T))
        u, w, t = split(m.q_old)
        dxh = Measure("dx", domain=dom.mesh, metadata={"quadrature_degree": 8})
        rec = {"dt": dt, "steps": nsteps, "converged": ok,
               "e_w": l2(w - qs[1], dxh) / l2(qs[1], dxh), "e_theta": l2(t - qs[2], dxh) / l2(qs[2], dxh),
               "e_u": l2(u - qs[0], dxh) / l2(qs[0], dxh),
               "max_rotation_rad": float(0.6 * 2.0 + 0.2)}
        rows.append(rec)
        print(rec)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "mms_temporal.csv", index=False)
    out = {}
    for k in ("e_w", "e_theta", "e_u"):
        e = df[k].values
        out[k] = {"errors": e.tolist(), "orders": (np.log(e[:-1] / e[1:]) / np.log(2.0)).tolist()}
    return out


# ------------------------------------------------------------------ Newton checks
def run_newton():
    dom, m = make(1.0, 1.0, MMS_H, 8, 8, 1.0e5, 0.3, "finite")
    xs = SpatialCoordinate(dom.mesh)
    qe = Expression(("0.01*x[0]*x[1]*x[1]", "sin(1.2*x[1])/1.2 - x[1]",
                     "(1 - cos(1.2*x[1]))/1.2 + 0.05*x[1]*x[1]*x[0]",
                     "0.2*x[1]*x[1]*sin(pi*x[0])", "1.2*x[1] + 0.1*x[1]*x[1]*x[0]"), degree=4)
    m.q.assign(interpolate(qe, m.V))
    rng = np.random.default_rng(1)
    v = Function(m.V)
    v.vector()[:] = rng.standard_normal(m.V.dim()) * 1e-2
    R = m.internal_work(m.q, m.q_test)
    Jf = derivative(R, m.q, m.dq_trial)
    R0 = assemble(R)
    Jv = assemble(Jf) * v.vector()
    q0 = m.q.vector().copy()
    taylor = []
    for eps in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4):
        m.q.vector()[:] = q0 + eps * v.vector()
        Re = assemble(R)
        r1 = (Re - R0).norm("l2")
        r2 = (Re - R0 - eps * Jv).norm("l2")
        taylor.append({"eps": eps, "first_order_remainder": r1, "second_order_remainder": r2})
    m.q.vector()[:] = q0
    t = pd.DataFrame(taylor)
    t["slope_second"] = np.r_[np.nan, np.log(t.second_order_remainder.values[:-1] / t.second_order_remainder.values[1:])
                              / np.log(t.eps.values[:-1] / t.eps.values[1:])]
    t.to_csv(OUT / "newton_taylor.csv", index=False)
    print(t.to_string())
    # Newton history: one large load step of the MMS problem from rest
    dom, m = make(1.0, 1.0, MMS_H, 8, 8, 1.0e5, 0.3, "finite")
    xs = SpatialCoordinate(dom.mesh)
    for lam in MMS_STEPS[:-1]:
        R = m.internal_work(m.q, m.q_test) - m.internal_work(exact_fields(xs, lam), m.q_test)
        newton(m, R, homogeneous(m.bcs), maxit=60)
    # record the last load step (0.75 -> 1.0, tip-rotation increment 0.3 rad) without line search
    R = m.internal_work(m.q, m.q_test) - m.internal_work(exact_fields(xs, 1.0), m.q_test)
    _, h2 = newton(m, R, homogeneous(m.bcs), maxit=40, rtol=1e-14, line_search=False)
    hist = pd.DataFrame({"iteration": range(len(h2)), "residual_l2": h2})
    hist.to_csv(OUT / "newton_history.csv", index=False)
    print(hist.to_string())
    r = np.array(h2)
    rates = (np.log(r[2:]) / np.log(r[1:-1]))[: max(0, len(r) - 2)]
    return {"taylor_slopes": t.slope_second.dropna().tolist(), "history": h2,
            "log_ratio_rates": rates.tolist()}


STUDIES = {"patch": run_patch, "objectivity": run_objectivity, "rollup": run_rollup, "cantilever": run_cantilever,
           "mms_spatial": run_mms_spatial, "mms_temporal": run_mms_temporal, "newton": run_newton}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("study", choices=[*STUDIES, "all"])
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    names = list(STUDIES) if a.study == "all" else [a.study]
    summary_path = OUT / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for name in names:
        t0 = time.time()
        summary[name] = STUDIES[name]()
        summary[name + "_wall_s"] = time.time() - t0
        summary_path.write_text(json.dumps(summary, indent=2, default=float))
        print(f"== {name} done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

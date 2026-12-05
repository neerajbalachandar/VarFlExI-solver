"""Manufactured solution for the coupled VarFlExI MMS (verification/mms_2).

Every field here is an analytic function of (x, t).  Nothing in this module
uses a discrete operator of the solver under test, so the sources built from
it are independent of the numerical solution.

Coordinates: x chordwise (leading edge at x=0), y spanwise in [0, b] (root
clamped at y=0), z normal.  Freestream U_inf = V (cos a, 0, sin a).

Manufactured unknowns
---------------------
* Plate (Reissner-Mindlin) state q*(x,y,t) = Phi(x,y) S(t), S = 1 - cos(W t):
  a pure twist about the bound-vortex line x = x_bv = pn*c,
      w*  = -(x - x_bv) Theta(y) S,       Theta(y) = theta0 (y/b)^2
      u*  =  a_u (x - x_bv) (y/b)^2 S,    v* = 0
      th* = grad(w*) + eps_s psi(x,y) S   (non-zero transverse shear)
  All fields vanish with their first span-derivative at the clamped root.
  Because u*, w* are linear in x and vanish at x_bv, the fluid's chord-line
  reconstruction keeps the bound vortex straight and fixed.  This avoids the
  logarithmically divergent self-induction of a curved line vortex, which has
  no convergent lifting-line limit.
  Finite-rotation targets (`finite_twist`, `finite_twist_cosine`; used with the
  solid rotation_model finite): chord sections rotate rigidly by
  phi(y,t) = theta0 Z(y/b) S(t) about x_bv, u* = (x-x_bv)(cos phi - 1) +
  a_u (x-x_bv) Z S, w* = -(x-x_bv) sin phi (still linear in x), and th* makes the
  director normal to the deformed surface plus eps_s psi S.  Not separable in t.
  The standalone spatial structural study may select `twist_cosine`, replacing
  `(y/b)^2` in both spanwise fields by `1 - cos(pi*y/(2b))` to avoid an
  accidentally P2-exact spatial target while preserving the straight bound line.
* Bound circulation Gamma*(y,t), vanishing with its slope at both ends.
* Free vorticity: an analytic compact vortex ring
      omega* = grad(rho) x m(t),  u_w* = curl(m x grad(phi)),  lap(phi) = rho,
  rho = rho0 (1 - r^2/R^2)^4 about the centre c(t) = c0 + U_c t.  u_w* is the
  exact decaying Biot-Savart velocity of omega*, with a dipole far field, so
  the ring also induces velocity on the wing.

Continuum models of the production fluid operators
--------------------------------------------------
The production lifting line (one chordwise panel, wake-coupled) is a set of
finite "staple" horseshoes: a bound segment on the 1/4-chord line and two
chordwise legs to the trailing edge.  Its spanwise continuum limit is a bound
line of strength Gamma(y) plus a chordwise sheet of legs of density
g(y) = -dGamma/dy (oriented bound -> trailing edge).  The control-point
(no-penetration) operator then contains a principal-value integral, evaluated
here by singularity subtraction.  The VPM sees the wing through FLOWUnsteady's
static particles (one regularized blob per segment midpoint); the continuum
limit of those blobs is evaluated by Gauss quadrature with the same
Gaussian-erf kernel and core size.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.special import erf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FOUR_PI = 4.0 * math.pi


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
FINITE_SHAPES = ("finite_twist", "finite_twist_cosine")


def load_config(path: Path | str | None = None) -> dict:
    path = Path(path) if path is not None else HERE / "mms_config.yaml"
    with open(path, encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def config_dir_of(cfg: dict | None) -> Path:
    """Directory of the production solver configs the MMS reads geometry/material from.

    ``config_dir`` in the MMS config is relative to the repository root (or
    absolute); default ``config`` (verification/mms_2), ``studies/common/baseline``
    for studies/mms (paper Table 3).
    """
    p = Path(str((cfg or {}).get("config_dir", "config")))
    return (p if p.is_absolute() else ROOT / p).resolve()


def production_geometry(config_dir: Path | str | None = None) -> dict:
    config_dir = Path(config_dir) if config_dir is not None else ROOT / "config"
    solid = yaml.safe_load((config_dir / "solid_params.yaml").read_text(encoding="utf-8"))
    fluid = yaml.safe_load((config_dir / "fluid_params.yaml").read_text(encoding="utf-8"))
    return {"solid": solid, "fluid": fluid}


@dataclass
class MMSTarget:
    span: float
    chord: float
    pn: float
    eta_cp: float
    rho_air: float
    vinf: float
    aoa_deg: float
    sigma_surface: float  # static-particle core size (m), FLOWUnsteady sigma_vlm_surf
    structure: dict = field(default_factory=dict)
    circulation: dict = field(default_factory=dict)
    ring: dict = field(default_factory=dict)
    # Production unsteady panel force (fluid 'unsteady_force_model'):
    # none -> 0, bernoulli -> +rho dGamma/dt A n, flowunsteady_legacy -> -rho dGamma/dt A n.
    unsteady_force_model: str = "none"

    @property
    def unsteady_force_sign(self) -> float:
        """Factor multiplying FLOWUnsteady's Funs = -rho dGamma/dt * area."""
        return {"none": 0.0, "bernoulli": -1.0, "flowunsteady_legacy": 1.0}[self.unsteady_force_model]

    # ---------------------------------------------------------------- setup
    @classmethod
    def from_config(cls, cfg: dict, config_dir: Path | str | None = None) -> "MMSTarget":
        # Default: the config_dir named in the MMS config (it used to be config/
        # regardless, so a study config pointing elsewhere mixed two geometries).
        prod = production_geometry(config_dir if config_dir is not None else config_dir_of(cfg))
        solid, fluid = prod["solid"], prod["fluid"]
        span = float(solid["span"])
        chord = float(solid["root_chord"])
        if abs(float(solid["tip_chord"]) - chord) > 1e-14 or float(solid.get("leading_edge_sweep", 0.0)) != 0.0:
            raise ValueError("The MMS target assumes the production rectangular, unswept planform")
        pn = float(fluid.get("eta_bv", 0.25))
        if abs(pn - 0.25) > 1e-14:
            raise ValueError("FLOWVLM places the bound vortex at pn=1/4; fluid eta_bv must be 0.25")
        if abs(float(fluid.get("eta_cp", 0.75)) - 0.75) > 1e-14:
            raise ValueError("FLOWVLM places the control point at pm=3/4; fluid eta_cp must be 0.75")
        fl = cfg.get("fluid", {})
        return cls(
            span=span, chord=chord, pn=pn,
            eta_cp=float(fluid.get("eta_cp", 0.75)),
            rho_air=float(fl.get("rho", fluid.get("rho", 1.225))),
            vinf=float(fl.get("vinf", fluid.get("vinf", 15.0))),
            aoa_deg=float(fl.get("aoa_deg", fluid.get("aoa_deg", 5.0))),
            sigma_surface=float(fl.get("sigma_surface", fluid.get("sigma_surface", 0.0025))) * span,
            structure=dict(cfg["target"]["structure"]),
            circulation=dict(cfg["target"]["circulation"]),
            ring=dict(cfg["target"]["ring"]),
            unsteady_force_model=str(fl.get("unsteady_force_model",
                                            fluid.get("unsteady_force_model", "none"))).strip().lower(),
        )

    @classmethod
    def from_manifest(cls, m: dict) -> "MMSTarget":
        ring = dict(m["ring"])
        return cls(span=m["span"], chord=m["chord"], pn=m["pn"], eta_cp=m["eta_cp"], rho_air=m["rho_air"],
                   vinf=m["vinf"], aoa_deg=m["aoa_deg"], sigma_surface=m["sigma_surface"],
                   structure=dict(m["structure"]), circulation=dict(m["circulation"]), ring=ring,
                   unsteady_force_model=m.get("unsteady_force_model", "none"))

    def manifest(self) -> dict:
        """Parameters shared with the Julia fluid hooks (fluid_mms.jl)."""
        return {
            "span": self.span, "chord": self.chord, "pn": self.pn, "eta_cp": self.eta_cp,
            "rho_air": self.rho_air, "vinf": self.vinf, "aoa_deg": self.aoa_deg,
            "uinf": self.uinf.tolist(), "sigma_surface": self.sigma_surface,
            "structure": self.structure, "circulation": self.circulation,
            "ring": {**self.ring, "center_velocity": self.ring_center_velocity.tolist()},
            "unsteady_force_model": self.unsteady_force_model,
        }

    @property
    def uinf(self) -> np.ndarray:
        a = math.radians(self.aoa_deg)
        return self.vinf * np.array([math.cos(a), 0.0, math.sin(a)])

    @property
    def x_bv(self) -> float:
        return self.pn * self.chord

    @property
    def x_cp(self) -> float:
        return self.eta_cp * self.chord

    @property
    def ring_center_velocity(self) -> np.ndarray:
        mode = self.ring.get("center_velocity", "freestream")
        if isinstance(mode, str):
            if mode != "freestream":
                raise ValueError("ring.center_velocity must be 'freestream' or a 3-vector")
            return self.uinf
        return np.asarray(mode, dtype=float)

    # ------------------------------------------------------------ structure
    def S(self, t, k=0):
        """Temporal profile S(t) = 1 - cos(W t) and its k-th derivative."""
        W = float(self.structure["omega"])
        t = np.asarray(t, dtype=float)
        if k == 0:
            return 1.0 - np.cos(W * t)
        if k == 1:
            return W * np.sin(W * t)
        if k == 2:
            return W * W * np.cos(W * t)
        if k == 3:
            return -W ** 3 * np.sin(W * t)
        raise ValueError(k)

    def plate_shape(self, x, y):
        """Spatial factor Phi(x,y) = (u, v, w, theta_x, theta_y) of q* = Phi S(t)."""
        st = self.structure
        b, c, xb = self.span, self.chord, self.x_bv
        eta = y / b
        th0, au, eps = float(st["theta0"]), float(st["a_u"]), float(st["eps_shear"])
        if st.get("shape") in FINITE_SHAPES:
            raise ValueError("finite targets are not separable: use plate_state(x, y, t, k)")
        if st.get("shape", "twist") == "p2_bending":
            # Exactly representable by the P2 mixed element (temporal study).
            w = th0 * b * eta ** 2
            return np.array([au * b * eta ** 2 + 0.0 * x, 0.0 * x, w + 0.0 * x,
                             0.0 * x, 2.0 * th0 * eta + 0.0 * x])
        shape = st.get("shape", "twist")
        if shape not in ("twist", "twist_cosine"):
            raise ValueError(f"unknown structure shape {shape}")
        if shape == "twist_cosine":
            span_shape = 1.0 - np.cos(0.5 * math.pi * eta)
            span_shape_y = 0.5 * math.pi / b * np.sin(0.5 * math.pi * eta)
        else:
            span_shape = eta ** 2
            span_shape_y = 2.0 * eta / b
        theta = th0 * span_shape
        theta_y = th0 * span_shape_y
        w = -(x - xb) * theta
        w_x = -theta
        w_y = -(x - xb) * theta_y
        u = au * (x - xb) * span_shape
        v = 0.0 * x
        psi_x = eta ** 2 * np.sin(math.pi * x / c)
        psi_y = eta ** 2 * np.cos(math.pi * x / c)
        return np.array([u, v, w, w_x + eps * psi_x, w_y + eps * psi_y])

    def _span_profile(self, eta):
        b = self.span
        if self.structure.get("shape") == "finite_twist":
            return eta ** 2, 2.0 * eta / b
        return 1.0 - np.cos(0.5 * math.pi * eta), 0.5 * math.pi / b * np.sin(0.5 * math.pi * eta)

    def _finite_state(self, x, y, t, k=0):
        """k-th time derivative (k <= 2) of the finite target (u, v, w, theta_x, theta_y)."""
        st = self.structure
        x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
        th0, au, eps = float(st["theta0"]), float(st["a_u"]), float(st["eps_shear"])
        eta = y / self.span
        Z, Z_y = self._span_profile(eta)
        xr = x - self.x_bv
        S = [self.S(t, j) for j in range(3)]
        phi = [th0 * Z * S[j] for j in range(3)]           # phi, phi_t, phi_tt
        c, s_ = np.cos(phi[0]), np.sin(phi[0])
        # g = cos(phi) - 1, h = -sin(phi) and their time derivatives
        g = [c - 1.0, -s_ * phi[1], -c * phi[1] ** 2 - s_ * phi[2]]
        h = [-s_, -c * phi[1], s_ * phi[1] ** 2 - c * phi[2]]
        if k > 2:
            raise ValueError(k)
        u = xr * g[k] + au * xr * Z * S[k]
        w = xr * h[k]
        if k == 0:
            th = self._finite_theta(x, y, t)
        else:   # theta derivatives (not used by the fluid): central differences in t
            dt = 1.0e-5
            if k == 1:
                th = (self._finite_theta(x, y, t + dt) - self._finite_theta(x, y, t - dt)) / (2 * dt)
            else:
                th = (self._finite_theta(x, y, t + dt) - 2 * self._finite_theta(x, y, t)
                      + self._finite_theta(x, y, t - dt)) / dt ** 2
        return np.array([u, 0.0 * x, w, th[0], th[1]])

    def _finite_theta(self, x, y, t):
        """theta with director = unit normal of the deformed surface, plus eps_s psi S."""
        st = self.structure
        th0, au, eps = float(st["theta0"]), float(st["a_u"]), float(st["eps_shear"])
        eta = y / self.span
        Z, Z_y = self._span_profile(eta)
        xr = x - self.x_bv
        S = self.S(t)
        phi, phi_y = th0 * Z * S, th0 * Z_y * S
        u_x = np.cos(phi) - 1.0 + au * Z * S
        u_y = -xr * np.sin(phi) * phi_y + au * xr * Z_y * S
        w_x, w_y = -np.sin(phi), -xr * np.cos(phi) * phi_y
        F1 = np.stack(np.broadcast_arrays(1.0 + u_x, 0.0 * u_x, w_x), axis=-1)
        F2 = np.stack(np.broadcast_arrays(u_y, 1.0 + 0.0 * u_y, w_y), axis=-1)
        n = np.cross(F1, F2)
        r = np.hypot(n[..., 0], n[..., 1])
        ratio = np.where(r > 1e-14, np.arctan2(r, n[..., 2]) / np.where(r > 1e-14, r, 1.0), 1.0 / n[..., 2])
        c = self.chord
        return np.array([-n[..., 0] * ratio + eps * eta ** 2 * np.sin(math.pi * x / c) * S,
                         -n[..., 1] * ratio + eps * eta ** 2 * np.cos(math.pi * x / c) * S])

    def plate_state(self, x, y, t, k=0):
        if self.structure.get("shape") in FINITE_SHAPES:
            return self._finite_state(x, y, t, k)
        return self.plate_shape(x, y) * self.S(t, k)

    def surface_point(self, x, y, t, k=0):
        """k-th time derivative of the deformed mid-surface point X*(x,y,t)."""
        u, v, w, _, _ = self.plate_state(x, y, t, k)
        if k == 0:
            return np.stack([x + u, y + v, w], axis=-1)
        return np.stack([u, v, w], axis=-1)

    def fluid_chord_point(self, xi, y, t, k=0):
        """Fluid chord-line reconstruction (1-xi) LE + xi TE (geom_receiver.jl)."""
        le = self.surface_point(0.0 * y, y, t, k)
        te = self.surface_point(self.chord + 0.0 * y, y, t, k)
        return (1.0 - xi) * le + xi * te

    def bv_point(self, y, t):
        return self.fluid_chord_point(self.pn, y, t)

    def te_point(self, y, t):
        return self.fluid_chord_point(1.0, y, t)

    def cp_point(self, y, t, k=0):
        return self.fluid_chord_point(self.eta_cp, y, t, k)

    def leg_vector(self, y, t):
        """d(y) = TE - BV of the fluid chord line."""
        return self.te_point(y, t) - self.bv_point(y, t)

    def cp_normal(self, y, t):
        """FLOWVLM normal cross(CP - A, B - A) with A,B on the straight bound line."""
        d = self.cp_point(y, t) - self.bv_point(y, t)
        n = np.cross(d, np.array([0.0, 1.0, 0.0]))
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    # --------------------------------------------------------- circulation
    def gamma_time(self, t, k=0):
        cfg = self.circulation
        G0, ag, Wg, ph = float(cfg["G0"]), float(cfg["a"]), float(cfg["omega"]), float(cfg["phase"])
        t = np.asarray(t, dtype=float)
        if k == 0:
            return G0 * (1.0 + ag * np.sin(Wg * t + ph))
        if k == 1:
            return G0 * ag * Wg * np.cos(Wg * t + ph)
        raise ValueError(k)

    def gamma_shape(self, y, k=0):
        """sin^2(pi eta)(1 + beta eta) and its k-th y-derivative."""
        b = self.span
        beta = float(self.circulation["beta"])
        eta = np.asarray(y, dtype=float) / b
        s, c = np.sin(math.pi * eta), np.cos(math.pi * eta)
        f = s * s
        fe = 2.0 * math.pi * s * c                 # d/d eta
        fee = 2.0 * math.pi ** 2 * (c * c - s * s)
        lin, line = 1.0 + beta * eta, beta
        if k == 0:
            return f * lin
        if k == 1:
            return (fe * lin + f * line) / b
        if k == 2:
            return (fee * lin + 2.0 * fe * line) / b ** 2
        raise ValueError(k)

    def gamma(self, y, t, kt=0, ky=0):
        return self.gamma_time(t, kt) * self.gamma_shape(y, ky)

    # ---------------------------------------------------------------- ring
    def _ring_constants(self):
        r = self.ring
        return float(r["rho0"]), float(r["radius"])

    def ring_center(self, t):
        return np.asarray(self.ring["center0"], dtype=float) + self.ring_center_velocity * float(t)

    def ring_moment(self, t, k=0):
        r = self.ring
        A = np.asarray(r["moment_amplitude"], dtype=float)
        W = float(r["moment_omega"])
        ph = np.asarray(r["moment_phase"], dtype=float)
        if k == 0:
            return np.array([A[0] * math.cos(W * t + ph[0]), A[1] * math.sin(W * t + ph[1]), A[2]])
        if k == 1:
            return np.array([-A[0] * W * math.sin(W * t + ph[0]), A[1] * W * math.cos(W * t + ph[1]), 0.0])
        raise ValueError(k)

    def _ring_profile(self, s):
        """rho, rho_s, rho_ss, P=rho-F, P_s, E=(rho-3F)/s, E_s as functions of s=r^2."""
        rho0, R = self._ring_constants()
        R2 = R * R
        z = s / R2
        inside = z < 1.0
        zi = np.where(inside, z, 0.0)
        one = 1.0 - zi
        rho = np.where(inside, rho0 * one ** 4, 0.0)
        rho_s = np.where(inside, -4.0 * rho0 * one ** 3 / R2, 0.0)
        rho_ss = np.where(inside, 12.0 * rho0 * one ** 2 / R2 ** 2, 0.0)
        # F = M/r^3, inside polynomial in z; outside C s^(-3/2)
        Pc = 1.0 / 3.0 - 4.0 / 5.0 + 6.0 / 7.0 - 4.0 / 9.0 + 1.0 / 11.0
        C = rho0 * R ** 3 * Pc
        F_in = rho0 * (1 / 3 - 4 / 5 * zi + 6 / 7 * zi ** 2 - 4 / 9 * zi ** 3 + 1 / 11 * zi ** 4)
        F_in_s = rho0 * (-4 / 5 + 12 / 7 * zi - 4 / 3 * zi ** 2 + 4 / 11 * zi ** 3) / R2
        E_in = rho0 / R2 * (-8 / 5 + 24 / 7 * zi - 8 / 3 * zi ** 2 + 8 / 11 * zi ** 3)
        E_in_s = rho0 / R2 ** 2 * (24 / 7 - 16 / 3 * zi + 24 / 11 * zi ** 2)
        so = np.where(inside, 1.0, s)
        F_out = C * so ** -1.5
        F_out_s = -1.5 * C * so ** -2.5
        E_out = -3.0 * C * so ** -2.5
        E_out_s = 7.5 * C * so ** -3.5
        F = np.where(inside, F_in, F_out)
        F_s = np.where(inside, F_in_s, F_out_s)
        E = np.where(inside, E_in, E_out)
        E_s = np.where(inside, E_in_s, E_out_s)
        return rho, rho_s, rho_ss, rho - F, rho_s - F_s, E, E_s

    def ring_fields(self, X, t):
        """u_w (N,3), J_w[i,j]=du_i/dx_j (N,3,3), omega, grad omega [i,j]=d_j w_i, d_t omega."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        x = X - self.ring_center(t)
        m = self.ring_moment(t)
        md = self.ring_moment(t, 1)
        s = np.einsum("ni,ni->n", x, x)
        rho, rho_s, rho_ss, P, P_s, E, E_s = self._ring_profile(s)
        xm = x @ m
        u = P[:, None] * m[None, :] - (E * xm)[:, None] * x
        I = np.eye(3)
        J = (2.0 * P_s[:, None, None] * m[None, :, None] * x[:, None, :]
             - 2.0 * (E_s * xm)[:, None, None] * x[:, :, None] * x[:, None, :]
             - E[:, None, None] * (x[:, :, None] * m[None, None, :] + xm[:, None, None] * I[None]))
        xcm = np.cross(x, m)
        omega = 2.0 * rho_s[:, None] * xcm
        A = np.array([[0.0, m[2], -m[1]], [-m[2], 0.0, m[0]], [m[1], -m[0], 0.0]])
        gw = (4.0 * rho_ss[:, None, None] * xcm[:, :, None] * x[:, None, :]
              + 2.0 * rho_s[:, None, None] * A[None])
        dtw = -np.einsum("nij,j->ni", gw, self.ring_center_velocity) + 2.0 * rho_s[:, None] * np.cross(x, md)
        return u, J, omega, gw, dtw

    # -------------------------------------------- static-particle wing field
    def _gauss_nodes(self, n_sub: int, n_pts: int):
        xg, wg = np.polynomial.legendre.leggauss(n_pts)
        edges = np.linspace(0.0, self.span, n_sub + 1)
        y = (0.5 * (edges[1:, None] - edges[:-1, None]) * xg[None, :] + 0.5 * (edges[1:, None] + edges[:-1, None])).ravel()
        w = (0.5 * (edges[1:, None] - edges[:-1, None]) * wg[None, :]).ravel()
        return y, w

    def wing_static_sources(self, t, n_sub=48, n_pts=6):
        """Positions, vector strengths (incl. quadrature weight) of the continuum static field."""
        y, w = self._gauss_nodes(n_sub, n_pts)
        bv = self.bv_point(y, t)
        d = self.leg_vector(y, t)
        gam = self.gamma(y, t)
        g = -self.gamma(y, t, ky=1)
        Xb = bv
        Vb = (gam * w)[:, None] * np.array([0.0, 1.0, 0.0])[None, :]
        Xl = bv + 0.5 * d
        Vl = (g * w)[:, None] * d
        return np.vstack([Xb, Xl]), np.vstack([Vb, Vl])

    def regularized_field(self, X, src_X, src_V, sigma):
        """Gaussian-erf Biot-Savart velocity and Jacobian (FLOWVPM convention)."""
        X = np.atleast_2d(X)
        U = np.zeros((X.shape[0], 3))
        J = np.zeros((X.shape[0], 3, 3))
        chunk = max(1, int(2e6 // max(src_X.shape[0], 1)))
        for a in range(0, X.shape[0], chunk):
            r = X[a:a + chunk, None, :] - src_X[None, :, :]
            rn = np.sqrt(np.einsum("nki,nki->nk", r, r))
            rho = rn / sigma
            g = erf(rho / math.sqrt(2.0)) - math.sqrt(2.0 / math.pi) * rho * np.exp(-0.5 * rho * rho)
            dg = math.sqrt(2.0 / math.pi) * rho * rho * np.exp(-0.5 * rho * rho)
            q = g / (FOUR_PI * rn ** 3)
            dq = dg / sigma / (FOUR_PI * rn ** 3) - 3.0 * g / (FOUR_PI * rn ** 4)
            vxr = np.cross(src_V[None, :, :], r)
            U[a:a + chunk] = np.einsum("nk,nki->ni", q, vxr)
            # d u_i / d x_l = dq r_l/r (v x r)_i + q eps_{ijl} v_j
            J1 = np.einsum("nk,nki,nkl->nil", dq / rn, vxr, r)
            # eps_{ijl} v_j summed with q -> matrix  [v]_x^T style
            Vs = src_V
            Wm = np.zeros((src_X.shape[0], 3, 3))
            Wm[:, 0, 1], Wm[:, 0, 2] = -Vs[:, 2], Vs[:, 1]
            Wm[:, 1, 0], Wm[:, 1, 2] = Vs[:, 2], -Vs[:, 0]
            Wm[:, 2, 0], Wm[:, 2, 1] = -Vs[:, 1], Vs[:, 0]
            J[a:a + chunk] = J1 + np.einsum("nk,kil->nil", q, Wm)
        return U, J

    def wing_static_field(self, X, t, **quad):
        sX, sV = self.wing_static_sources(t, **quad)
        return self.regularized_field(X, sX, sV, self.sigma_surface)

    # ------------------------------------------------- full VPM target state
    def vpm_state(self, X, t):
        """Total velocity/Jacobian, omega, and the rVPM sources at X."""
        uw, Jw, om, gw, dtw = self.ring_fields(X, t)
        ub, Jb = self.wing_static_field(X, t)
        u = self.uinf[None, :] + uw + ub
        J = Jw + Jb
        adv = np.einsum("nij,nj->ni", gw, u)
        stretch_T = np.einsum("nji,nj->ni", J, om)  # (grad u)^T omega (FLOWVPM transposed)
        s_omega = dtw + adv - stretch_T
        om2 = np.einsum("ni,ni->n", om, om)
        wjw = np.einsum("ni,nij,nj->n", om, J, om)
        Z = np.where(om2 > 0, 0.2 * wjw / np.where(om2 > 0, om2, 1.0), 0.0)
        return {"u": u, "J": J, "omega": om, "s_omega": s_omega, "Z": Z}

    # ------------------------------------------------ continuum lifting line
    @staticmethod
    def segment_kernel(P, A, B):
        """Unit-strength straight finite vortex A->B at P (FLOWVLM, unregularized), incl 1/4pi."""
        r0 = B - A
        r1 = P - A
        r2 = P - B
        c = np.cross(r1, r2)
        c2 = np.einsum("...i,...i->...", c, c)
        n1 = np.linalg.norm(r1, axis=-1)
        n2 = np.linalg.norm(r2, axis=-1)
        f = np.einsum("...i,...i->...", r0, r1 / n1[..., None] - r2 / n2[..., None])
        return c * (f / (FOUR_PI * c2))[..., None]

    def _pv_legs(self, P, y0, t, n_sub=24, n_pts=16):
        """PV integral over eta of g(eta) K_leg(P; eta), singular at eta = y0.

        Uses F(eta) = g K (eta - y0) (smooth) and subtraction of F(y0).
        """
        P = np.atleast_2d(P)
        y0 = np.atleast_1d(y0)
        out = np.zeros_like(P)
        b = self.span
        xg, wg = np.polynomial.legendre.leggauss(n_pts)

        def Ffun(eta, Pk, yk):
            A = self.bv_point(eta, t)
            B = A + self.leg_vector(eta, t)
            K = self.segment_kernel(Pk[None, :], A, B)
            return (-self.gamma(eta, t, ky=1) * (eta - yk))[:, None] * K

        for k in range(P.shape[0]):
            yk = float(y0[k])
            eps = 1e-6 * b
            F0 = 0.5 * (Ffun(np.array([yk + eps]), P[k], yk) + Ffun(np.array([yk - eps]), P[k], yk))[0]
            total = F0 * math.log((b - yk) / yk)
            for lo, hi in ((0.0, yk), (yk, b)):
                # grade the sub-intervals toward the singular point
                frac = np.linspace(0.0, 1.0, n_sub + 1) ** 2
                edges = (lo + (hi - lo) * frac) if lo == yk else (hi - (hi - lo) * frac)[::-1]
                a_, b_ = edges[:-1], edges[1:]
                eta = (0.5 * (b_ - a_)[:, None] * xg[None, :] + 0.5 * (b_ + a_)[:, None]).ravel()
                w = (0.5 * (b_ - a_)[:, None] * wg[None, :]).ravel()
                F = Ffun(eta, P[k], yk)
                total = total + np.einsum("n,ni->i", w / (eta - yk), F - F0[None, :])
            out[k] = total
        return out

    def _bound_line_at(self, P, t, n_sub=48, n_pts=8):
        """Straight bound line strength Gamma(eta) along y_hat at x_bv (P off the line)."""
        eta, w = self._gauss_nodes(n_sub, n_pts)
        X = self.bv_point(eta, t)
        r = np.atleast_2d(P)[:, None, :] - X[None, :, :]
        rn = np.linalg.norm(r, axis=-1)
        yhat = np.array([0.0, 1.0, 0.0])
        cr = np.cross(yhat[None, None, :], r)
        return np.einsum("k,nki->ni", self.gamma(eta, t) * w, cr / (FOUR_PI * rn[..., None] ** 3))

    def bc_source(self, y_cp, t, include_vkin: bool = True):
        """r*(y) = [u_vlm(CP*) + U_inf + u_w*(CP*) + Vkin*] . n*  (FLOWVLM RHS sign).

        include_vkin=False omits the surface (kinematic) velocity from the
        manufactured BC; it is only used by the diagnostic variant that
        attributes errors to FLOWUnsteady's Vkin = 0 at the control points.
        """
        y_cp = np.atleast_1d(np.asarray(y_cp, dtype=float))
        P = self.cp_point(y_cp, t)
        n = self.cp_normal(y_cp, t)
        u_vlm = self._bound_line_at(P, t) + self._pv_legs(P, y_cp, t)
        uw = self.ring_fields(P, t)[0]
        vkin = -self.cp_point(y_cp, t, k=1) if include_vkin else 0.0 * P
        V = u_vlm + self.uinf[None, :] + uw + vkin
        return np.einsum("ni,ni->n", V, n), {"u_vlm": u_vlm, "u_ring": uw, "vkin": vkin, "normal": n}

    def line_load(self, y, t):
        """Continuum aerodynamic line load f*(y,t) [N/m] of the production force law."""
        y = np.atleast_1d(np.asarray(y, dtype=float))
        P = self.bv_point(y, t)
        u_legs = self._pv_legs(P, y, t)
        uw = self.ring_fields(P, t)[0]
        V = self.uinf[None, :] + uw + u_legs  # bound line straight: self-induction 0, Vtran 0
        yhat = np.array([0.0, 1.0, 0.0])
        gam = self.gamma(y, t)
        f_kj = self.rho_air * gam[:, None] * np.cross(V, yhat[None, :])
        d = self.leg_vector(y, t)
        area = np.cross(d, yhat[None, :]) / (1.0 - self.pn)
        f_uns = self.unsteady_force_sign * (-self.rho_air) * self.gamma(y, t, kt=1)[:, None] * area
        return f_kj + f_uns

    # --------------------------------------- Chebyshev representation of f*
    def line_load_chebyshev(self, times, n_cheb=96):
        """f*(y,t) at first-kind Chebyshev nodes for each time (interior points only)."""
        k = np.arange(n_cheb)
        xc = np.cos(math.pi * (k + 0.5) / n_cheb)  # descending in (-1,1)
        y = 0.5 * self.span * (1.0 - xc)
        vals = np.stack([self.line_load(y, float(t)) for t in times])
        return y, vals

    @staticmethod
    def chebyshev_interpolate(y_nodes, values, y, span):
        """Barycentric interpolation on first-kind Chebyshev nodes."""
        n = len(y_nodes)
        k = np.arange(n)
        w = (-1.0) ** k * np.sin(math.pi * (k + 0.5) / n)
        y = np.atleast_1d(y)
        diff = y[:, None] - y_nodes[None, :]
        exact = np.isclose(diff, 0.0, atol=1e-15 * span)
        diff = np.where(exact, 1.0, diff)
        C = w[None, :] / diff
        out = (C @ values) / C.sum(axis=1)[:, None]
        hit = exact.any(axis=1)
        if hit.any():
            out[hit] = values[np.argmax(exact[hit], axis=1)]
        return out

    def panel_forces(self, edges, t, n_pts=8):
        """Exact panel resultants F*_j = int_{panel} f* dy (Gauss on each panel)."""
        xg, wg = np.polynomial.legendre.leggauss(n_pts)
        a_, b_ = edges[:-1], edges[1:]
        y = (0.5 * (b_ - a_)[:, None] * xg[None, :] + 0.5 * (b_ + a_)[:, None]).ravel()
        w = (0.5 * (b_ - a_)[:, None] * wg[None, :]).ravel()
        f = self.line_load(y, t)
        return (w[:, None] * f).reshape(len(a_), n_pts, 3).sum(axis=1)


def level_tables(target: MMSTarget, n_span: int, dt: float, nsteps: int, alpha_f: float,
                 n_cheb: int = 96, include_vkin: bool = True) -> dict:
    """Tables a coupled MMS level needs, all from the analytic target.

    * r_star[k][i]: BC source at fluid callback k (time (k)*dt, k=0..nsteps-1)
      and control point i (panel centres, midpoint sampling).
    * line-load Chebyshev samples at the solid force-stage times
      t_n + (1-alpha_f) dt, n = 0..nsteps-1.
    """
    b = target.span
    y_cp = (np.arange(n_span) + 0.5) * b / n_span
    fluid_times = np.arange(nsteps) * dt
    r_star = np.stack([target.bc_source(y_cp, t, include_vkin)[0] for t in fluid_times])
    stage_times = np.arange(nsteps) * dt + (1.0 - alpha_f) * dt
    y_nodes, f_vals = target.line_load_chebyshev(stage_times, n_cheb)
    return {"y_cp": y_cp, "fluid_times": fluid_times, "r_star": r_star,
            "stage_times": stage_times, "cheb_y": y_nodes, "cheb_f": f_vals}


def write_json(path: Path, data: Any) -> None:
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        raise TypeError(type(o))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, default=conv, indent=1), encoding="utf-8")

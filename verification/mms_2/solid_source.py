"""FEniCS side of the VarFlExI MMS: exact plate target, source and error norms.

The manufactured plate state q*(x,y,t) of `target.MMSTarget` is written as an
exact UFL expression of `SpatialCoordinate` (no interpolation), and the source
is the weak residual of the continuum plate equations evaluated on it:

    s(t; dq) = m(q*_tt, dq) + c(q*_t, dq) + a(q*; dq) - l_aero(f*(t); dq)

The forms m, c, a below are an *independent* transcription of the documented
Reissner-Mindlin model (Green-Lagrange membrane strain, Rayleigh damping on
the reference stiffness); they do not call ReissnerMindlinModel, so a defect in
the production forms appears as a non-convergent error instead of cancelling.
Free-edge tractions of q* are contained in the weak residual automatically.

rotation_model 'finite' (solid_cfg): the geometrically exact director plate
of ReissnerMindlinModel(rotation_model='finite') is transcribed independently:
the director is built by the Rodrigues formula (own series), the internal
virtual work is the UFL derivative of the strain-energy density with respect
to (grad u, grad w, theta, grad theta) -- the production code writes the strain
variations by hand -- and the director rotary inertia uses the exact second
time derivative of d(theta*(t)) (production: J a + H[v, v] at the stage).
The finite targets (shape finite_twist / finite_twist_cosine) are a finite
twist of straight chord sections about x = x_bv with the director normal to
the deformed mid-surface plus a transverse-shear perturbation; they are not
separable in time, so their time derivatives are taken by UFL differentiation
with respect to t.

l_aero is the continuum interface load of the selected force-transfer
operator: 'uniform_chord' (CRM: panel pressure uniform across the chord) or
'line_at_force_point' (MC-CRM / RBF: line load on the bound vortex x = c/4,
where the production force acts).
"""

from __future__ import annotations

import math

import numpy as np
from dolfin import (Constant, FacetNormal, Function, FunctionSpace, Identity, MeshFunction,
                    SpatialCoordinate, VectorFunctionSpace, as_vector, assemble, avg, cos, dot,
                    dS, dx, facets, grad, inner, outer, project, sin, split, sym, tr, Measure)
from dolfin import Form as CompiledForm
from ufl import as_matrix, atan, conditional, cross, diff, lt, sqrt, variable

from target import FINITE_SHAPES, MMSTarget

COMPONENTS = ("u", "v", "w", "theta_x", "theta_y")
_SERIES = 1.0e-3   # use the Taylor series below this value of phi^2 (truncation < 1e-16)


def _sinc_sq(x):
    """sin(sqrt(x))/sqrt(x) (own series; independent of solid/utils/finite_rotation.py)."""
    return conditional(lt(x, _SERIES), 1.0 - x / 6.0 + x * x / 120.0 - x ** 3 / 5040.0,
                       sin(sqrt(x)) / sqrt(x))


def _cosc_sq(x):
    """(1 - cos(sqrt(x)))/x."""
    return conditional(lt(x, _SERIES), 0.5 - x / 24.0 + x * x / 720.0 - x ** 3 / 40320.0,
                       (1.0 - cos(sqrt(x))) / x)


def _atanc_sq(x):
    """atan(sqrt(x))/sqrt(x)."""
    return conditional(lt(x, _SERIES), 1.0 - x / 3.0 + x * x / 5.0 - x ** 3 / 7.0,
                       atan(sqrt(x)) / sqrt(x))


def director_rodrigues(theta):
    """d = exp(skew(omega)) e3 with omega = (theta_y, -theta_x, 0) (Rodrigues formula)."""
    om = as_vector((theta[1], -theta[0], 0.0))
    e3 = as_vector((0.0, 0.0, 1.0))
    x = dot(om, om)
    oe = cross(om, e3)
    return e3 + _sinc_sq(x) * oe + _cosc_sq(x) * cross(om, oe)


class PlateMMS:
    def __init__(self, target: MMSTarget, model, solid_cfg: dict, quadrature_degree: int = 8,
                 load_mode: str | None = "uniform_chord"):
        self.T = target
        self.model = model
        self.mesh = model.domain.mesh
        self.qd = int(quadrature_degree)
        self.dxq = dx(domain=self.mesh, metadata={"quadrature_degree": self.qd})
        self.t = Constant(0.0)
        self.X = SpatialCoordinate(self.mesh)
        self.E = float(solid_cfg["E"]); self.nu = float(solid_cfg["nu"])
        self.rho = float(solid_cfg["rho_s"])
        self.h = float(solid_cfg["root_chord"]) * float(solid_cfg["thickness_ratio"])
        self.kappa = float(solid_cfg["kappa_shear"])
        self.eta_m = float(solid_cfg["eta_m"]); self.eta_k = float(solid_cfg["eta_k"])
        self.nonlinear = bool(solid_cfg.get("geometric_nonlinearity", True))
        self.quad_inplane = bool(solid_cfg.get("include_quadratic_inplane_strain", True))
        self.rotation_model = str(solid_cfg.get("rotation_model", "small") or "small").strip().lower()
        if self.rotation_model not in ("small", "finite"):
            raise ValueError(f"rotation_model {self.rotation_model!r}")
        self.finite = self.rotation_model == "finite"
        if self.finite and not self.nonlinear:
            raise ValueError("rotation_model finite requires geometric_nonlinearity true")
        ri = solid_cfg.get("rotary_inertia")
        self.rotary = str(ri).strip().lower() if ri not in (None, "", "None") else (
            "director" if self.finite else "linear")
        if self.rotary == "director" and not self.finite:
            raise ValueError("rotary_inertia director requires rotation_model finite")
        self.shape = str(target.structure.get("shape", "twist"))
        # Time as a UFL variable: q*(t) of the finite targets is not separable.
        self.tv = variable(self.t)
        self._time_diff = self.finite or self.shape in FINITE_SHAPES
        self._forms = {}
        self.load_mode = load_mode
        if load_mode is not None:
            self.Vf = VectorFunctionSpace(self.mesh, "CG", 4, dim=3)
            self.f_fun = Function(self.Vf)
            if load_mode == "line_at_force_point":
                # The production lifting-line force acts on the bound vortex
                # (1/4 c); MC-CRM / RBF transfer it about that line (audit F4).
                if target.unsteady_force_sign != 0.0:
                    raise ValueError("line_at_force_point: the unsteady force part acts at mid-chord; "
                                     "run the line-load MMS with unsteady_force_model none")
                xcp = target.pn * target.chord
                markers = MeshFunction("size_t", self.mesh, 1, 0)
                for f in facets(self.mesh):
                    mp = f.midpoint()
                    if abs(mp.x() - xcp) < 1e-10 and not f.exterior():
                        markers[f] = 1
                if sum(markers.array()) == 0:
                    raise RuntimeError("line_at_force_point load needs mesh edges on x = c/4 (nx multiple of 4)")
                self.dS_cp = Measure("dS", domain=self.mesh, subdomain_data=markers,
                                     metadata={"quadrature_degree": self.qd})
            elif load_mode != "uniform_chord":
                raise ValueError(load_mode)

    # ------------------------------------------------------------- target
    def _Sufl(self, k):
        W = float(self.T.structure["omega"])
        if k == 0:
            return 1.0 - cos(W * self.t)
        if k == 1:
            return W * sin(W * self.t)
        if k == 2:
            return W * W * cos(W * self.t)
        raise ValueError(k)

    def shape_ufl(self):
        x, y = self.X[0], self.X[1]
        T = self.T
        st = T.structure
        b, c, xb = T.span, T.chord, T.x_bv
        eta = y / b
        th0, au, eps = float(st["theta0"]), float(st["a_u"]), float(st["eps_shear"])
        shape = st.get("shape", "twist")
        if shape in FINITE_SHAPES:
            raise ValueError("finite targets are not separable; use state_ufl()")
        if shape == "p2_bending":
            return (au * b * eta ** 2, 0.0 * x, th0 * b * eta ** 2, 0.0 * x, 2.0 * th0 * eta)
        if shape == "twist_cosine":
            span_shape = 1.0 - cos(0.5 * math.pi * eta)
            span_shape_y = 0.5 * math.pi / b * sin(0.5 * math.pi * eta)
        elif shape == "twist":
            span_shape = eta ** 2
            span_shape_y = 2.0 * eta / b
        else:
            raise ValueError(f"unknown structure shape {shape}")
        theta = th0 * span_shape
        theta_y = th0 * span_shape_y
        w = -(x - xb) * theta
        w_x = -theta
        w_y = -(x - xb) * theta_y
        u = au * (x - xb) * span_shape
        return (u, 0.0 * x, w, w_x + eps * eta ** 2 * sin(math.pi * x / c),
                w_y + eps * eta ** 2 * cos(math.pi * x / c))

    def state_ufl(self):
        """(u, v, w, theta_x, theta_y) of q*(x, y, t) as UFL in the time variable self.tv.

        The finite targets: chord sections rotate rigidly by phi(y, t) = theta0 Z(y/b) S(t)
        about x = x_bv (u, w stay linear in x, so the fluid's bound vortex stays straight):
            u = (x - x_bv)(cos phi - 1) + a_u (x - x_bv) Z S,  v = 0,  w = -(x - x_bv) sin phi,
        theta = theta_n + eps_s psi S, where d(theta_n) is the unit normal of the deformed
        mid-surface (zero transverse shear) and psi = (y/b)^2 (sin(pi x/c), cos(pi x/c)).
        The spatial gradients entering theta_n are written analytically, so that UFL can
        differentiate the state in time (diff does not pass through grad).
        """
        x, y = self.X[0], self.X[1]
        T = self.T
        st = T.structure
        W = float(st["omega"])
        S = 1.0 - cos(W * self.tv)
        if self.shape not in FINITE_SHAPES:
            u, v, w, tx, ty = self.shape_ufl()
            return u * S, v * S, w * S, tx * S, ty * S
        b, c, xb = T.span, T.chord, T.x_bv
        eta = y / b
        th0, au, eps = float(st["theta0"]), float(st["a_u"]), float(st["eps_shear"])
        if self.shape == "finite_twist":
            Z, Z_y = eta ** 2, 2.0 * eta / b
        else:  # finite_twist_cosine
            Z, Z_y = 1.0 - cos(0.5 * math.pi * eta), 0.5 * math.pi / b * sin(0.5 * math.pi * eta)
        phi, phi_y = th0 * Z * S, th0 * Z_y * S
        xr = x - xb
        u = xr * (cos(phi) - 1.0) + au * xr * Z * S
        w = -xr * sin(phi)
        u_x, u_y = cos(phi) - 1.0 + au * Z * S, -xr * sin(phi) * phi_y + au * xr * Z_y * S
        w_x, w_y = -sin(phi), -xr * cos(phi) * phi_y
        n = cross(as_vector((1.0 + u_x, 0.0, w_x)), as_vector((u_y, 1.0, w_y)))
        a = _atanc_sq((n[0] ** 2 + n[1] ** 2) / n[2] ** 2)
        tx = -n[0] / n[2] * a + eps * eta ** 2 * sin(math.pi * x / c) * S
        ty = -n[1] / n[2] * a + eps * eta ** 2 * cos(math.pi * x / c) * S
        return u, 0.0 * x, w, tx, ty

    def q_exact(self, k=0):
        """(u_vec, w, theta_vec) of d^k q*/dt^k as UFL at time self.t."""
        if self._time_diff:
            f = list(self.state_ufl())
            for _ in range(k):
                f = [diff(c, self.tv) for c in f]
            return as_vector((f[0], f[1])), f[2], as_vector((f[3], f[4]))
        u, v, w, tx, ty = self.shape_ufl()
        s = self._Sufl(k)
        return as_vector((u * s, v * s)), w * s, as_vector((tx * s, ty * s))

    # ------------------------------------------- independent plate physics
    def _N(self, eps):
        return self.E * self.h / (1.0 - self.nu ** 2) * ((1.0 - self.nu) * eps + self.nu * tr(eps) * Identity(2))

    def _M(self, kap):
        return self.E * self.h ** 3 / (12.0 * (1.0 - self.nu ** 2)) * ((1.0 - self.nu) * kap + self.nu * tr(kap) * Identity(2))

    def _kGh(self):
        return self.kappa * self.E / (2.0 * (1.0 + self.nu)) * self.h

    def internal(self, q, dq):
        if self.finite:
            return self.internal_finite(q, dq)
        return self.internal_small(q, dq)

    def internal_finite(self, q, dq):
        """Geometrically exact plate: delta Pi of psi(E, kappa, gamma) by UFL differentiation.

        F = [I; 0] + grad(u, w) (3x2), d = d(theta), grad d = (dd/dtheta) grad theta,
        E = (F^T F - I)/2, kappa = -(F^T grad d + grad d^T F)/2, gamma = F^T d,
        psi = N(E):E/2 + M(kappa):kappa/2 + kGh gamma.gamma/2 (St. Venant-Kirchhoff resultants).
        """
        u, w, th = q
        du, dw, dth = dq
        Gu, Gw, Th, GTh = variable(grad(u)), variable(grad(w)), variable(th), variable(grad(th))
        F = as_matrix(((1.0 + Gu[0, 0], Gu[0, 1]), (Gu[1, 0], 1.0 + Gu[1, 1]), (Gw[0], Gw[1])))
        d = director_rodrigues(Th)
        Gd = diff(d, Th) * GTh
        E = 0.5 * (F.T * F - Identity(2))
        kap = -0.5 * (F.T * Gd + Gd.T * F)
        gam = F.T * d
        psi = 0.5 * inner(self._N(E), E) + 0.5 * inner(self._M(kap), kap) + 0.5 * self._kGh() * inner(gam, gam)
        return (inner(diff(psi, Gu), grad(du)) + inner(diff(psi, Gw), grad(dw))
                + inner(diff(psi, Th), dth) + inner(diff(psi, GTh), grad(dth))) * self.dxq

    def internal_small(self, q, dq):
        u, w, th = q
        du, dw, dth = dq
        if self.nonlinear:
            eps = sym(grad(u)) + 0.5 * outer(grad(w), grad(w))
            deps = sym(grad(du)) + sym(outer(grad(w), grad(dw)))
            if self.quad_inplane:
                eps = eps + 0.5 * grad(u).T * grad(u)
                deps = deps + sym(grad(u).T * grad(du))
        else:
            eps = sym(grad(u)); deps = sym(grad(du))
        return (inner(self._N(eps), deps) + inner(self._M(sym(grad(th))), sym(grad(dth)))
                + self._kGh() * inner(grad(w) - th, grad(dw) - dth)) * self.dxq

    def linear_stiffness(self, q, dq):
        u, w, th = q
        du, dw, dth = dq
        return (inner(self._N(sym(grad(u))), sym(grad(du))) + inner(self._M(sym(grad(th))), sym(grad(dth)))
                + self._kGh() * inner(grad(w) - th, grad(dw) - dth)) * self.dxq

    def mass(self, a, dq):
        au, aw, ath = a
        du, dw, dth = dq
        return (self.rho * self.h * (inner(au, du) + aw * dw)
                + self.rho * self.h ** 3 / 12.0 * inner(ath, dth)) * self.dxq

    def inertia(self, dq):
        """Inertial virtual work of q*: linear M a, or the director rotary inertia
        rho h^3/12 d_tt . delta d with d_tt the exact second time derivative of d(theta*(t))."""
        a = self.q_exact(2)
        if self.rotary != "director":
            return self.mass(a, dq)
        au, aw, _ = a
        du, dw, dth = dq
        th = self.q_exact(0)[2]
        d_tt = diff(diff(director_rodrigues(th), self.tv), self.tv)
        Th = variable(th)
        dd = diff(director_rodrigues(Th), Th) * dth
        return (self.rho * self.h * (inner(au, du) + aw * dw)
                + self.rho * self.h ** 3 / 12.0 * inner(d_tt, dd)) * self.dxq

    # --------------------------------------------------------------- load
    def set_line_load(self, y_nodes, values):
        """Interpolate f*(y) (Chebyshev samples) into the CG4 load function."""
        coords = self.Vf.tabulate_dof_coordinates()
        y = coords[:, 1]
        vec = np.empty(len(y))
        # dof ordering: each dof belongs to one component; find its component
        for comp in range(3):
            dofs = np.asarray(self.Vf.sub(comp).dofmap().dofs(), dtype=np.int64)
            vec[dofs] = MMSTarget.chebyshev_interpolate(y_nodes, values[:, comp:comp + 1], y[dofs],
                                                        self.T.span)[:, 0]
        self.f_fun.vector().set_local(vec)
        self.f_fun.vector().apply("insert")

    def aero_load(self, dq):
        du, dw, _ = dq
        disp = as_vector((du[0], du[1], dw))
        if self.load_mode == "uniform_chord":
            return dot(self.f_fun, disp) / self.T.chord * self.dxq
        return dot(avg(self.f_fun), avg(disp)) * self.dS_cp(1)

    # ------------------------------------------------------------ sources
    def _cached(self, key, build):
        """Finite path: compile the (large) source form once; it depends on t only through self.t."""
        if key not in self._forms:
            self._forms[key] = CompiledForm(build())
        return self._forms[key]

    def dynamic_source(self, time, dq, with_load=True):
        self.t.assign(float(time))

        def build():
            q = self.q_exact(0); v = self.q_exact(1)
            inert = self.inertia(dq) if self._time_diff else self.mass(self.q_exact(2), dq)
            form = (inert + self.eta_m * self.mass(v, dq) + self.eta_k * self.linear_stiffness(v, dq)
                    + self.internal(q, dq))
            if with_load and self.load_mode is not None:
                form = form - self.aero_load(dq)
            return form
        if self._time_diff:
            return self._cached(("dynamic", id(dq), bool(with_load)), build)
        return build()

    def static_source(self, time, dq):
        self.t.assign(float(time))
        if self._time_diff:
            return self._cached(("static", id(dq)), lambda: self.internal(self.q_exact(0), dq))
        return self.internal(self.q_exact(0), dq)

    def term_visibility(self, time):
        """How strongly the finite-rotation terms enter the source at q*(time).

        Per block (u, w, theta) of the assembled dynamic source s (no aerodynamic load):
          finite_vs_small  |s - s_small| / |s|, s_small = the small-rotation model (von Karman /
                           Green-Lagrange membrane, linear curvature, shear and rotary inertia)
                           evaluated on the same q*: the part of s that only the finite terms produce;
          rotary_inertia   |rotary inertia| / |s| (theta block);
          director_inertia |director - linear rotary inertia| / |s| (theta block).
        A finite-rotation MMS discriminates a defect in those terms only where these ratios are
        well above the discretisation error.
        """
        from dolfin import TestFunction
        if not self.finite:
            return {}
        self.t.assign(float(time))
        dq = split(TestFunction(self.model.V))
        V = self.model.V
        blocks = {"u": V.sub(0).dofmap().dofs(), "w": V.sub(1).dofmap().dofs(), "theta": V.sub(2).dofmap().dofs()}
        q = self.q_exact(0); v = self.q_exact(1); a = self.q_exact(2)
        damp = self.eta_m * self.mass(v, dq) + self.eta_k * self.linear_stiffness(v, dq)
        s_fin = assemble(self.inertia(dq) + damp + self.internal_finite(q, dq)).get_local()
        s_sml = assemble(self.mass(a, dq) + damp + self.internal_small(q, dq)).get_local()
        th_dofs = blocks["theta"]
        _, _, dth = dq
        rot_lin = assemble(self.rho * self.h ** 3 / 12.0 * inner(a[2], dth) * self.dxq).get_local()
        out = {"time": float(time)}
        for name, dofs in blocks.items():
            ref = float(np.linalg.norm(s_fin[dofs]))
            out[f"finite_vs_small_{name}"] = float(np.linalg.norm((s_fin - s_sml)[dofs])) / ref if ref > 0 else float("nan")
        ref = float(np.linalg.norm(s_fin[th_dofs]))
        if self.rotary == "director":
            u_, w_, _ = dq
            rot_dir = (assemble(self.inertia(dq)).get_local()
                       - assemble(self.rho * self.h * (inner(a[0], u_) + a[1] * w_) * self.dxq).get_local())
            out["rotary_inertia_theta"] = float(np.linalg.norm(rot_dir[th_dofs])) / ref
            out["director_inertia_theta"] = float(np.linalg.norm((rot_dir - rot_lin)[th_dofs])) / ref
        else:
            out["rotary_inertia_theta"] = float(np.linalg.norm(rot_lin[th_dofs])) / ref
        return out

    def assemble_source(self, form):
        vec = assemble(form)
        return vec

    # ----------------------------------------------------- initial / exact
    def project_exact(self, time, k=0):
        self.t.assign(float(time))
        u, w, th = self.q_exact(k)
        return project(as_vector((u[0], u[1], w, th[0], th[1])), self.model.V,
                       form_compiler_parameters={"quadrature_degree": self.qd})

    # ------------------------------------------------------------- errors
    def errors(self, q_fun, time):
        """Relative L2 errors per component and H1-seminorm errors (w, theta)."""
        self.t.assign(float(time))
        ue, we, the = self.q_exact(0)
        uh, wh, thh = split(q_fun)
        d = lambda f: float(assemble(f * self.dxq))
        nU = math.sqrt(max(d(inner(ue, ue)), 0.0))
        nW = math.sqrt(max(d(we * we), 0.0))
        nT = math.sqrt(max(d(inner(the, the)), 0.0))
        nWg = math.sqrt(max(d(inner(grad(we), grad(we))), 0.0))
        nTg = math.sqrt(max(d(inner(grad(the), grad(the))), 0.0))
        out = {}
        for name, num, ref, scale in (
                ("u", uh[0], ue[0], nU), ("v", uh[1], ue[1], nU), ("w", wh, we, nW),
                ("theta_x", thh[0], the[0], nT), ("theta_y", thh[1], the[1], nT)):
            err = math.sqrt(max(d((num - ref) ** 2), 0.0))
            out[f"abs_{name}"] = err
            out[f"e_{name}"] = err / scale if scale > 0 else float("nan")
        out["e_w_h1"] = math.sqrt(max(d(inner(grad(wh - we), grad(wh - we))), 0.0)) / nWg if nWg > 0 else float("nan")
        out["e_theta_h1"] = math.sqrt(max(d(inner(grad(thh - the), grad(thh - the))), 0.0)) / nTg if nTg > 0 else float("nan")
        out["norm_u"], out["norm_w"], out["norm_theta"] = nU, nW, nT
        return out

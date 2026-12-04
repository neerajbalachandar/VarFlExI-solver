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

from target import MMSTarget

COMPONENTS = ("u", "v", "w", "theta_x", "theta_y")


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

    def q_exact(self, k=0):
        """(u_vec, w, theta_vec) of d^k q*/dt^k as UFL at time self.t."""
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
    def dynamic_source(self, time, dq, with_load=True):
        self.t.assign(float(time))
        q = self.q_exact(0); v = self.q_exact(1); a = self.q_exact(2)
        form = (self.mass(a, dq) + self.eta_m * self.mass(v, dq) + self.eta_k * self.linear_stiffness(v, dq)
                + self.internal(q, dq))
        if with_load and self.load_mode is not None:
            form = form - self.aero_load(dq)
        return form

    def static_source(self, time, dq):
        self.t.assign(float(time))
        return self.internal(self.q_exact(0), dq)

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

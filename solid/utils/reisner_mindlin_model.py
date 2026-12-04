from dolfin import *
import numpy as np


from .generalized_alpha import GeneralizedAlphaIntegrator
from .finite_rotation import ufl_director_derivatives


class ReissnerMindlinModel:
    """Mixed Reissner--Mindlin plate model with generalized-alpha time stepping.

    ``rotation_model="small"`` (default, unchanged): when
    ``geometric_nonlinearity`` is enabled, membrane kinematics use the
    Green--Lagrange mid-surface metric strain, while curvature sym(grad theta),
    shear grad(w) - theta and rotary inertia remain linear in the rotations
    (a moderate-rotation, von Karman-type plate).

    ``rotation_model="finite"``: geometrically exact (Simo--Fox type) plate with
    the exponential-map director d(theta) of ``finite_rotation.py`` and
    F = grad(X + u) (3x2):
        E = 1/2 (F^T F - I),  kappa = -1/2 (F^T grad d + grad d^T F),  gamma = F^T d,
    St. Venant--Kirchhoff resultants in (E, kappa, gamma), director rotary
    inertia rho h^3/12 (d_tt . delta d) (``rotary_inertia="director"``).  It
    reduces exactly to the small model at first order in theta.  See
    studies/finite_rotations/DESIGN.md.  Not a materially nonlinear model.

    Credits to fenics_shells for the original Reissner--Mindlin implementation.
    """

    def __init__(
        self,
        domain,
        E,
        nu,
        rho_s,
        eta_m,
        eta_k,
        kappa_shear,
        dt,
        alpha_m=0.42105263157894735,  # Chung-Hulbert old-state weights, rho_inf = 0.9
        alpha_f=0.47368421052631576,
        geometric_nonlinearity=True,
        include_quadratic_inplane_strain=True,
        quadrature_degree=None,
        added_mass_factor=0.0,
        added_mass_fluid_density=0.0,
        rotation_model="small",
        rotary_inertia=None,
    ):
        self.domain = domain
        self.E = float(E)
        self.nu = float(nu)
        self.rho_s = float(rho_s)
        self.rho = Constant(self.rho_s)
        self.eta_m = Constant(float(eta_m))
        self.eta_k = Constant(float(eta_k))
        self.kappa_shear = Constant(float(kappa_shear))
        self.h = domain.h
        measure_metadata = {} if quadrature_degree is None else {"quadrature_degree": int(quadrature_degree)}
        self.dx = dx(domain=domain.mesh, metadata=measure_metadata)
        self.dt = dt
        # Kept configurable so the previous linear formulation remains an
        # available baseline without changing the mixed-space/FSI interfaces.
        self.geometric_nonlinearity = bool(geometric_nonlinearity)
        # False retains the preceding von Karman membrane approximation; true
        # (the default) adds 1/2 grad(u)^T grad(u) for the Green--Lagrange
        # mid-surface metric strain.
        self.include_quadratic_inplane_strain = bool(include_quadratic_inplane_strain)
        self.integrator = GeneralizedAlphaIntegrator(dt, Constant(alpha_m), Constant(alpha_f))
        self.gamma = self.integrator.gamma
        self.beta = self.integrator.beta
        self.I2 = Identity(2)
        # Implicit non-circulatory (added) mass of the surrounding fluid, see
        # added_mass_form. 0 (the default) leaves the residual unchanged.
        self.added_mass_factor = float(added_mass_factor)
        self.added_mass_fluid_density = float(added_mass_fluid_density)
        if self.added_mass_factor < 0.0 or self.added_mass_fluid_density < 0.0:
            raise ValueError("added_mass_factor and added_mass_fluid_density must be nonnegative")
        self.added_mass_enabled = self.added_mass_factor != 0.0 and self.added_mass_fluid_density != 0.0
        self.rotation_model = str(rotation_model).strip().lower()
        if self.rotation_model not in ("small", "finite"):
            raise ValueError(f"rotation_model must be 'small' or 'finite', got {rotation_model!r}")
        if self.rotation_model == "finite" and not self.geometric_nonlinearity:
            raise ValueError("rotation_model 'finite' requires geometric_nonlinearity true")
        if rotary_inertia is None:
            rotary_inertia = "director" if self.rotation_model == "finite" else "linear"
        self.rotary_inertia = str(rotary_inertia).strip().lower()
        if self.rotary_inertia not in ("linear", "director"):
            raise ValueError("rotary_inertia must be 'linear' or 'director'")
        if self.rotary_inertia == "director" and self.rotation_model != "finite":
            raise ValueError("rotary_inertia 'director' requires rotation_model 'finite'")
        self.finite = self.rotation_model == "finite"
        if self.finite and quadrature_degree is None:
            # The director contains sin/cos of |theta|: FFC's automatic degree
            # estimate would be very high. Degree 6 integrates the P2 polynomial
            # parts exactly; its effect on the transcendental parts is checked by
            # the MMS of studies/finite_rotations (orders 3 / 2 retained).
            self.dx = dx(domain=domain.mesh, metadata={"quadrature_degree": 6})

        self._build_spaces()
        self._build_state()
        self._build_bcs()
        # self._build_forms() # Commented and check out what is the fault here, added the below line to correct as it was similar. where is the defn?
        self.build_residual_forms()

    def _build_spaces(self):
        mesh = self.domain.mesh
        U_el = VectorElement("CG", mesh.ufl_cell(), 2, dim=2)
        W_el = FiniteElement("CG", mesh.ufl_cell(), 2)
        T_el = VectorElement("CG", mesh.ufl_cell(), 2, dim=2)
        mixed_element = MixedElement([U_el, W_el, T_el])
        self.V = FunctionSpace(mesh, mixed_element)
        self.Vt = VectorFunctionSpace(mesh, "CG", 1, dim=3)
        self.Vsig = TensorFunctionSpace(mesh, "DG", 0, shape=(2, 2))
        self.t_aero = Function(self.Vt, name="AerodynamicTraction")

    def _build_state(self):
        self.dq_trial = TrialFunction(self.V)
        self.q_test = TestFunction(self.V)
        self.q = Function(self.V, name="PlateState")
        self.q_old = Function(self.V)
        self.v_old = Function(self.V)
        self.a_old = Function(self.V)
        self.dq_newton = Function(self.V)
        self.linear_solver = LUSolver("mumps")
        self.sig = Function(self.Vsig, name="MembraneStress")

    def _build_bcs(self):
        u_zero_2d = Constant((0.0, 0.0))

        # print("========== BC DEBUG ==========")
        # print("V              :", self.V)
        # print("V.sub(0)       :", self.V.sub(0))
        # print("V.sub(1)       :", self.V.sub(1))
        # print("V.sub(2)       :", self.V.sub(2))
        # print("u_zero_2d      :", u_zero_2d)
        # print("is_left_boundary:", self.domain.is_left_boundary)
        # print("type:", type(self.domain.is_left_boundary))
        # print("==============================")
        
        
        # self.bc_u = DirichletBC(self.V.sub(0), u_zero_2d, self.domain.is_left_boundary)     
        # self.bc_w = DirichletBC(self.V.sub(1), Constant(0.0), self.domain.is_left_boundary)
        # self.bc_theta = DirichletBC(self.V.sub(2), u_zero_2d, self.domain.is_left_boundary)

# Why is left BC import failing previously?
        left = CompiledSubDomain("near(x[1], 0.0) && on_boundary")

        self.bc_u = DirichletBC(self.V.sub(0), Constant((0.0, 0.0)), left)
        self.bc_w = DirichletBC(self.V.sub(1), Constant(0.0), left)
        self.bc_theta = DirichletBC(self.V.sub(2), Constant((0.0, 0.0)), left)

        self.bcs = [self.bc_u, self.bc_w, self.bc_theta]

    def split_state(self, q_fun):
        if isinstance(q_fun, tuple):
            return q_fun
        return split(q_fun)

    def membrane_strain(self, u_mem):
        """Small (linear) membrane strain, retained for reference stiffness."""
        return sym(grad(u_mem))

    def nonlinear_membrane_strain(self, u_mem, w):
        """Green--Lagrange mid-surface membrane strain at the current state.

        With the default settings this is
        sym(grad(u)) + 1/2 grad(u).T*grad(u) + 1/2 grad(w) outer grad(w).
        Disabling ``include_quadratic_inplane_strain`` recovers the prior
        von Karman membrane strain.
        """
        grad_u = grad(u_mem)
        grad_w = grad(w)
        eps = self.membrane_strain(u_mem) + 0.5 * outer(grad_w, grad_w)
        if self.include_quadratic_inplane_strain:
            eps += 0.5 * dot(grad_u.T, grad_u)
        return eps

    def nonlinear_membrane_variation(self, u_mem, w, delta_u, delta_w):
        """Consistent virtual von Karman membrane strain.

        The transverse part contains the current ``w`` and virtual ``delta_w``;
        evaluating ``nonlinear_membrane_strain(delta_u, delta_w)`` here would
        be mathematically incorrect.
        """
        eps_virtual = self.membrane_strain(delta_u) + sym(
            outer(grad(w), grad(delta_w))
        )
        if self.include_quadratic_inplane_strain:
            eps_virtual += sym(dot(grad(u_mem).T, grad(delta_u)))
        return eps_virtual

    def curvature(self, theta):
        return sym(grad(theta))

    def shear_strain(self, theta, w):
        return grad(w) - theta

    def membrane_stress(self, u_mem):
        """Linear membrane resultant used by the reference stiffness form."""
        eps = self.membrane_strain(u_mem)
        return self.membrane_stress_from_strain(eps)

    def membrane_stress_from_strain(self, eps):
        coeff = self.E * self.h / (1.0 - self.nu ** 2)
        return coeff * ((1.0 - self.nu) * eps + self.nu * tr(eps) * self.I2)

    def nonlinear_membrane_stress(self, u_mem, w):
        """Membrane resultant corresponding to the selected nonlinear strain."""
        return self.membrane_stress_from_strain(self.nonlinear_membrane_strain(u_mem, w))

    def bending_moment(self, theta):
        return self.bending_moment_from_curvature(self.curvature(theta))

    def bending_moment_from_curvature(self, kap):
        coeff = self.E * self.h ** 3 / (12.0 * (1.0 - self.nu ** 2))
        return coeff * ((1.0 - self.nu) * kap + self.nu * tr(kap) * self.I2)

    # ------------------------------------------------ finite-rotation kinematics
    def deformation_gradient(self, u_mem, w):
        """F = grad(X + u) of the mid-surface map, 3x2 (reference plate in the x-y plane)."""
        u3 = as_vector((u_mem[0], u_mem[1], w))
        return grad(u3) + as_matrix(((1.0, 0.0), (0.0, 1.0), (0.0, 0.0)))

    def finite_strains(self, q_state):
        """(E, kappa, gamma, F, d, J, hess) of the geometrically exact plate at a state."""
        u_mem, w, theta = self.split_state(q_state)
        F = self.deformation_gradient(u_mem, w)
        d, J, hess = ufl_director_derivatives(theta)
        E = 0.5 * (F.T * F - self.I2)
        kap = -0.5 * (F.T * grad(d) + grad(d).T * F)
        gam = F.T * d
        return E, kap, gam, F, d, J, hess

    def finite_strain_variations(self, q_state, q_test):
        """Gateaux derivatives (delta E, delta kappa, delta gamma) at q_state in direction q_test."""
        E, kap, gam, F, d, J, _ = self.finite_strains(q_state)
        du, dw, dth = self.split_state(q_test)
        dF = grad(as_vector((du[0], du[1], dw)))
        dd = J * dth
        dE = sym(F.T * dF)
        dkap = -0.5 * (dF.T * grad(d) + F.T * grad(dd) + grad(dd).T * F + grad(d).T * dF)
        dgam = dF.T * d + F.T * dd
        return dE, dkap, dgam

    def shear_stiffness(self):
        return self.kappa_shear * Constant(self.E / (2.0 * (1.0 + self.nu))) * self.h

    def strain_energy_density(self, q_state):
        """1/2 N:E + 1/2 M:kappa + 1/2 Q.gamma of the active rotation model."""
        if self.finite:
            E, kap, gam, *_ = self.finite_strains(q_state)
        else:
            u_mem, w, theta = self.split_state(q_state)
            E = (self.nonlinear_membrane_strain(u_mem, w) if self.geometric_nonlinearity
                 else self.membrane_strain(u_mem))
            kap, gam = self.curvature(theta), self.shear_strain(theta, w)
        return (0.5 * inner(self.membrane_stress_from_strain(E), E)
                + 0.5 * inner(self.bending_moment_from_curvature(kap), kap)
                + 0.5 * self.shear_stiffness() * inner(gam, gam))

    def membrane_strain_state(self, q_state):
        """Membrane strain of the active model (used by the stress/strain outputs)."""
        u_mem, w, _ = self.split_state(q_state)
        if self.finite:
            return self.finite_strains(q_state)[0]
        return self.nonlinear_membrane_strain(u_mem, w) if self.geometric_nonlinearity else self.membrane_strain(u_mem)

    def curvature_state(self, q_state):
        if self.finite:
            return self.finite_strains(q_state)[1]
        return self.curvature(self.split_state(q_state)[2])

    def inertia_form(self, q_state, v_state, a_state, q_test):
        """Inertial virtual work.  linear: M a.  director: translational rho h u_tt . du
        plus rho h^3/12 (J a_theta + H[v_theta, v_theta]) . (J dtheta) at the state theta."""
        if self.rotary_inertia == "linear":
            return self.mass_form(a_state, q_test)
        _, _, theta = self.split_state(q_state)
        _, v_w, v_th = self.split_state(v_state)
        a_u, a_w, a_th = self.split_state(a_state)
        du, dw, dth = self.split_state(q_test)
        _, J, hess = ufl_director_derivatives(theta)
        d_tt = J * a_th + hess(v_th)
        return (self.rho * self.h * (inner(a_u, du) + a_w * dw) * self.dx
                + self.rho * self.h ** 3 / 12.0 * inner(d_tt, J * dth) * self.dx)

    def displacement_3d(self, q_fun):
        u_mem, w, _theta = self.split_state(q_fun)
        return as_vector((u_mem[0], u_mem[1], w))

    def mass_form(self, q_trial, q_test):
        if isinstance(q_trial, tuple):
            u_t, w_t, theta_t = q_trial
        else:
            u_t, w_t, theta_t = split(q_trial)

        if isinstance(q_test, tuple):
            u_x, w_x, theta_x = q_test
        else:
            u_x, w_x, theta_x = split(q_test)

        inertia_rot = self.rho * self.h ** 3 / 12.0
        return self.rho * self.h * (inner(u_t, u_x) + w_t * w_x) * self.dx + inertia_rot * inner(
            theta_t, theta_x
        ) * self.dx

    def added_mass_density(self):
        """Chordwise 2-D flat-plate heave added mass per unit area (kg/m^2).

        mu(x, y) = factor * rho_f * c(y) * 2 sqrt(xi (1 - xi)),
        xi = (x - x_le(y)) / c(y); its chordwise integral is
        factor * rho_f * pi c^2 / 4, the non-circulatory heave mass of a flat
        plate per unit span (strip theory). Its pitch inertia is twice the 2-D
        value, which is acceptable for a spanwise-bending plate with small
        twist (review/changes_validation.md sec. 6.4).
        """
        d = self.domain
        xs = SpatialCoordinate(d.mesh)
        c_y = Constant(d.root_chord) + Constant(d.tip_chord - d.root_chord) * xs[1] / Constant(d.span)
        xle_y = Constant(d.leading_edge_sweep) * xs[1] / Constant(d.span)
        xi = (xs[0] - xle_y) / c_y
        xi_prod = xi * (1.0 - xi)
        return (Constant(self.added_mass_factor * self.added_mass_fluid_density) * c_y * 2.0
                * sqrt(conditional(gt(xi_prod, 0.0), xi_prod, 0.0)))

    def added_mass_form(self, q_trial, q_test):
        """Fluid added-mass form (transverse w only): int mu w_a w_t dA (degree-8 quadrature)."""
        _, w_a, _ = q_trial if isinstance(q_trial, tuple) else split(q_trial)
        _, w_t, _ = q_test if isinstance(q_test, tuple) else split(q_test)
        dx_added = dx(domain=self.domain.mesh, metadata={"quadrature_degree": 8})
        return self.added_mass_density() * w_a * w_t * dx_added

    def added_mass_per_span(self):
        """FE integral of the added-mass density divided by the span (kg/m)."""
        dx_added = dx(domain=self.domain.mesh, metadata={"quadrature_degree": 8})
        return float(assemble(self.added_mass_density() * dx_added)) / self.domain.span

    def stiffness_form(self, q_trial, q_test):
        """Linear elastic bilinear form and Rayleigh reference stiffness."""
        if isinstance(q_trial, tuple):
            u_t, w_t, theta_t = q_trial
        else:
            u_t, w_t, theta_t = split(q_trial)

        if isinstance(q_test, tuple):
            u_x, w_x, theta_x = q_test
        else:
            u_x, w_x, theta_x = split(q_test)

        eps_x = self.membrane_strain(u_x)
        kap_x = self.curvature(theta_x)
        gam_t = self.shear_strain(theta_t, w_t)
        gam_x = self.shear_strain(theta_x, w_x)

        N_t = self.membrane_stress(u_t)
        M_t = self.bending_moment(theta_t)
        G_shear = Constant(self.E / (2.0 * (1.0 + self.nu)))
        K_shear = self.kappa_shear * G_shear * self.h
        return (
            inner(N_t, eps_x) * self.dx
            + inner(M_t, kap_x) * self.dx
            + K_shear * inner(gam_t, gam_x) * self.dx
        )

    def damping_form(self, q_trial, q_test):
        """Reference/initial-stiffness Rayleigh damping.

        ``eta_k`` multiplies the linear reference stiffness, not the nonlinear
        internal-force functional.  This keeps C = eta_m M + eta_k K_ref a
        velocity-linear damping operator with the original units/meaning.
        """
        return self.eta_m * self.mass_form(q_trial, q_test) + self.eta_k * self.stiffness_form(
            q_trial, q_test
        )

    def external_work(self, q_test):
        # The active FSI solver applies transferred nodal loads directly to its
        # algebraic right-hand side.  It intentionally does not add this form
        # to self.residual; doing both would double-count aerodynamic loading.
        v_disp = self.displacement_3d(q_test)
        return dot(v_disp, self.t_aero) * self.domain.ds_aero(1)

    def internal_work(self, q_state, q_test):
        """Internal virtual work at a displacement state.

        In the nonlinear branch this is
        int[N:delta(E_m) + M:delta(kappa) + Q.delta(gamma)] dOmega.
        It is a residual (linear in ``q_test``), rather than a bilinear
        stiffness form, so UFL can construct its complete consistent tangent.
        """
        return sum(self.internal_work_components(q_state, q_test).values())

    def internal_work_components(self, q_state, q_test):
        """Return membrane, bending, and shear contributions separately."""
        if self.finite:
            E, kap, gam, *_ = self.finite_strains(q_state)
            dE, dkap, dgam = self.finite_strain_variations(q_state, q_test)
            return {
                "membrane": inner(self.membrane_stress_from_strain(E), dE) * self.dx,
                "bending": inner(self.bending_moment_from_curvature(kap), dkap) * self.dx,
                "shear": self.shear_stiffness() * inner(gam, dgam) * self.dx,
            }
        u_mem, w, theta = self.split_state(q_state)
        delta_u, delta_w, delta_theta = self.split_state(q_test)
        if self.geometric_nonlinearity:
            eps_virtual = self.nonlinear_membrane_variation(u_mem, w, delta_u, delta_w)
            N = self.nonlinear_membrane_stress(u_mem, w)
        else:
            eps_virtual = self.membrane_strain(delta_u)
            N = self.membrane_stress(u_mem)
        M = self.bending_moment(theta)
        gamma = self.shear_strain(theta, w)
        delta_kappa = self.curvature(delta_theta)
        delta_gamma = self.shear_strain(delta_theta, delta_w)
        G_shear = Constant(self.E / (2.0 * (1.0 + self.nu)))
        K_shear = self.kappa_shear * G_shear * self.h
        return {
            "membrane": inner(N, eps_virtual) * self.dx,
            "bending": inner(M, delta_kappa) * self.dx,
            "shear": K_shear * inner(gamma, delta_gamma) * self.dx,
        }

    def manufactured_weak_load(self, q_state, velocity_state, acceleration_state, q_test):
        """Evaluate the production inertial, damping, and internal weak operators.

        This is the continuous-equation MMS load functional. It deliberately
        returns a variational form, not a reconstructed pointwise body force,
        so the verification uses the constitutive and damping operators that
        the solver actually advances. ``q_state``, velocity and acceleration
        are supplied at one common physical time. For a continuous-equation
        MMS, this time is the force evaluation time t_(n+1-alpha_f*dt); do not
        pass mixed alpha_m/alpha_f stage states here. The production residual
        separately retains its generalized-alpha stage evaluation. The state
        coefficients must be mesh-attached UFL fields (for example Functions
        or tuples of Functions), not bare DOLFIN Expressions, because these
        forms take spatial gradients.
        """
        return (
            self.mass_form(acceleration_state, q_test)
            + self.damping_form(velocity_state, q_test)
            + self.internal_work(q_state, q_test)
        )

    def build_residual_forms(self):
        q_u, q_w, q_th = split(self.q)
        qo_u, qo_w, qo_th = split(self.q_old)
        vo_u, vo_w, vo_th = split(self.v_old)
        ao_u, ao_w, ao_th = split(self.a_old)

        a_u_new = self.integrator.update_a(q_u, qo_u, vo_u, ao_u, ufl=True)
        a_w_new = self.integrator.update_a(q_w, qo_w, vo_w, ao_w, ufl=True)
        a_th_new = self.integrator.update_a(q_th, qo_th, vo_th, ao_th, ufl=True)

        v_u_new = self.integrator.update_v(a_u_new, qo_u, vo_u, ao_u, ufl=True)
        v_w_new = self.integrator.update_v(a_w_new, qo_w, vo_w, ao_w, ufl=True)
        v_th_new = self.integrator.update_v(a_th_new, qo_th, vo_th, ao_th, ufl=True)

        a_alpha = (
            self.integrator.average(ao_u, a_u_new, self.integrator.alpha_m),
            self.integrator.average(ao_w, a_w_new, self.integrator.alpha_m),
            self.integrator.average(ao_th, a_th_new, self.integrator.alpha_m),
        )
        v_alpha = (
            self.integrator.average(vo_u, v_u_new, self.integrator.alpha_f),
            self.integrator.average(vo_w, v_w_new, self.integrator.alpha_f),
            self.integrator.average(vo_th, v_th_new, self.integrator.alpha_f),
        )
        q_alpha = (
            self.integrator.average(qo_u, q_u, self.integrator.alpha_f),
            self.integrator.average(qo_w, q_w, self.integrator.alpha_f),
            self.integrator.average(qo_th, q_th, self.integrator.alpha_f),
        )

        # Rayleigh damping stays velocity-linear with the reference operators in
        # both rotation models (not objective under finite rigid rotation; the
        # finite-rotation verification runs undamped, DESIGN.md).
        self.residual = (
            (self.inertia_form(q_alpha, v_alpha, a_alpha, self.q_test) if self.rotary_inertia == "director"
             else self.mass_form(a_alpha, self.q_test))
            + self.damping_form(v_alpha, self.q_test)
            # Internal force is evaluated at q_{n+alpha_f}, consistently with
            # the existing generalized-alpha displacement interpolation.
            + self.internal_work(q_alpha, self.q_test)
        )
        if self.added_mass_enabled:
            # Implicit added mass at the same generalized-alpha acceleration
            # stage a_(n+1-alpha_m) as the structural inertia; it is not part of
            # damping_form, so Rayleigh damping stays on the structural mass.
            # Carried implicitly because as an explicit fluid load it makes the
            # staggered coupling unstable when m_added >> m_plate.
            self.residual = self.residual + self.added_mass_form(a_alpha, self.q_test)
        # Differentiating the complete residual includes all material and
        # geometric tangent terms from both quadratic membrane contributions.
        self.jacobian = derivative(self.residual, self.q, self.dq_trial)
        return self.residual, self.jacobian

    def update_fields(self):
        self.integrator.update_fields(self.q, self.q_old, self.v_old, self.a_old)

    def compute_strain_energy(self):
        if self.finite:
            return assemble(self.strain_energy_density(self.q_old) * self.dx)
        u_mem_t, w_t, theta_t = split(self.q_old)
        if self.geometric_nonlinearity:
            eps_mem = self.nonlinear_membrane_strain(u_mem_t, w_t)
            N_mem = self.membrane_stress_from_strain(eps_mem)
        else:
            eps_mem = self.membrane_strain(u_mem_t)
            N_mem = self.membrane_stress_from_strain(eps_mem)
        return assemble(
            0.5 * inner(N_mem, eps_mem) * dx
            + 0.5 * inner(self.bending_moment(theta_t), self.curvature(theta_t)) * dx
            + 0.5
            * self.kappa_shear
            * (self.E / (2.0 * (1.0 + self.nu)))
            * self.h
            * inner(self.shear_strain(theta_t, w_t), self.shear_strain(theta_t, w_t))
            * dx
        )

    def compute_surface_strain_rms(self):
        """Area RMS of the top/bottom plate-surface strain tensors."""
        u_mem, w, theta = split(self.q_old)
        if self.finite:
            eps_mem = self.membrane_strain_state(self.q_old)
            eps_bend = 0.5 * self.h * self.curvature_state(self.q_old)
        else:
            eps_mem = (
                self.nonlinear_membrane_strain(u_mem, w)
                if self.geometric_nonlinearity
                else self.membrane_strain(u_mem)
            )
            eps_bend = 0.5 * self.h * self.curvature(theta)
        eps_top = eps_mem + eps_bend
        eps_bottom = eps_mem - eps_bend
        measure = self.dx if self.finite else dx(domain=self.domain.mesh)
        area = assemble(Constant(1.0) * measure)
        if area <= 0.0:
            raise RuntimeError("Cannot compute surface strain on a zero-area mesh")
        mean_square = (
            assemble(inner(eps_top, eps_top) * measure)
            + assemble(inner(eps_bottom, eps_bottom) * measure)
        ) / (2.0 * area)
        return float(np.sqrt(max(mean_square, 0.0)))

    def compute_kinetic_energy(self):
        if self.rotary_inertia == "director":
            v_u, v_w, v_th = split(self.v_old)
            _, J, _ = ufl_director_derivatives(split(self.q_old)[2])
            Jv = J * v_th
            return 0.5 * assemble(self.rho * self.h * (inner(v_u, v_u) + v_w * v_w) * self.dx
                                  + self.rho * self.h ** 3 / 12.0 * inner(Jv, Jv) * self.dx)
        return 0.5 * assemble(self.mass_form(self.v_old, self.v_old))

    def compute_added_mass_kinetic_energy(self):
        """Kinetic energy of the entrained fluid, 1/2 int mu w_dot^2 dA (0 when off)."""
        if not self.added_mass_enabled:
            return 0.0
        return 0.5 * assemble(self.added_mass_form(self.v_old, self.v_old))

    def compute_damping_increment(self, dt_value):
        return float(dt_value) * assemble(self.damping_form(self.v_old, self.v_old))

    def extract_dof_maps(self):
        dofs_u_x = np.asarray(self.V.sub(0).sub(0).dofmap().dofs(), dtype=np.int64)
        dofs_u_y = np.asarray(self.V.sub(0).sub(1).dofmap().dofs(), dtype=np.int64)
        dofs_w = np.asarray(self.V.sub(1).dofmap().dofs(), dtype=np.int64)
        return dofs_u_x, dofs_u_y, dofs_w


__all__ = ["ReissnerMindlinModel"]

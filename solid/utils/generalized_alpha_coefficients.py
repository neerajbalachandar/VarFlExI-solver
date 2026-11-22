"""Dependency-free generalized-alpha coefficient and update equations.

These arithmetic helpers are shared by the DOLFIN integrator, the standalone and
validation solid scripts and the scalar oscillator verification, so every path
uses the same coefficients. They also accept UFL/DOLFIN expressions through
their ordinary arithmetic.

Convention (Chung & Hulbert 1993): alpha_m and alpha_f are OLD-state weights,

    x_alpha = alpha * x_n + (1 - alpha) * x_(n+1),

the inertia is evaluated at a_(n+1-alpha_m) and the internal/damping/external
forces at the alpha_f stage. Second-order accuracy requires

    gamma = 1/2 - alpha_m + alpha_f,     beta = (1 - alpha_m + alpha_f)^2 / 4,

and unconditional stability requires alpha_m <= alpha_f <= 1/2. For a target
spectral radius rho_inf at infinite frequency

    alpha_m = (2 rho_inf - 1) / (rho_inf + 1),   alpha_f = rho_inf / (rho_inf + 1).

(The previous version combined the complements of these weights with
gamma = 1/2 + alpha_m - alpha_f, which has a parasitic root
-alpha_m/(1-alpha_m) = -1.375 for rho_inf = 0.9: unconditionally unstable.)
"""


def parameters(alpha_m, alpha_f):
    """Newmark gamma, beta for second-order accuracy with old-state weights."""
    gamma = 0.5 - alpha_m + alpha_f
    beta = 0.25 * (1.0 - alpha_m + alpha_f) ** 2
    return gamma, beta


def parameters_from_spectral_radius(rho_inf):
    """Old-state weights (alpha_m, alpha_f) of the Chung-Hulbert rho-infinity method."""
    rho = float(rho_inf)
    if not 0.0 <= rho <= 1.0:
        raise ValueError("rho_inf must lie in [0, 1]")
    return (2.0 * rho - 1.0) / (rho + 1.0), rho / (rho + 1.0)


def check_stable(alpha_m, alpha_f, tol=1e-12):
    """Raise unless the old-state weights satisfy alpha_m <= alpha_f <= 1/2."""
    am, af = float(alpha_m), float(alpha_f)
    if not (am <= af + tol and af <= 0.5 + tol):
        raise ValueError(
            f"generalized-alpha weights alpha_m={am:.6g}, alpha_f={af:.6g} violate "
            "alpha_m <= alpha_f <= 1/2 (old-state convention): the scheme is not "
            "unconditionally stable. Use parameters_from_spectral_radius(rho_inf)."
        )


def acceleration(q_new, q_old, v_old, a_old, dt, beta):
    return (q_new - q_old - dt * v_old) / (beta * dt**2) - (1.0 - 2.0 * beta) / (2.0 * beta) * a_old


def velocity(a_new, v_old, a_old, dt, gamma):
    return v_old + dt * ((1.0 - gamma) * a_old + gamma * a_new)


def intermediate(old, new, alpha):
    return alpha * old + (1.0 - alpha) * new

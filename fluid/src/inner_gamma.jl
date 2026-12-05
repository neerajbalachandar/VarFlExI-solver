# Inner fixed-point iteration on the bound circulation (revision plan P0).
#
# FLOWUnsteady's step is explicit in the newest unsteady wake: the spanwise
# particles of strength dGamma = Gamma^n - Gamma^(n-1) are shed AFTER the VLM
# solve, so the solve at step n sees the particle shed at step n-1 and not its
# own.  At large plunge velocity this one-step lag has a gain of order one for
# a period-2 mode of Gamma (studies/heathcote_validation/README.md, Known
# issue).  FLOWUnsteady damps it with the under-relaxation
# Gamma <- r Gamma + (1-r) Gamma_prev (fluid key `relaxation`), which is a
# phase-lagging filter.
#
# With `inner_gamma_iterations: K > 0` the solve becomes the fixed point
#
#     Gamma = S( V_vpm + V_new(Gamma - Gamma_prev) )
#
# where V_new is the velocity that the unsteady particles of the CURRENT
# iterate induce at the control points.  Each sweep sheds those particles into
# a scratch particle field with FLOWUnsteady's own `shed_wake` (same
# positions, strengths, cores and criterion as the real shedding), evaluates
# their velocity with the field's own kernel (direct sum), re-solves the VLM,
# and updates Gamma with Aitken's dynamic relaxation (Irons-Tuck / Kuettler-
# Wall).  The real shedding after the solve is unchanged.  The VPM velocity
# stored for the force evaluation (`Vvpm`, `Vvpm_AB`, ...) is restored to the
# value without the scratch particles, so the force path is the same as
# before; only Gamma changes.  The outer relaxation is applied after the loop
# only if 0 < relaxation < 1 (use relaxation: 1.0 with inner iterations).
#
# K = 0 (the default) keeps `vlm_rlx` a Float64, so FLOWUnsteady's own
# method runs and the default path is bitwise unchanged.

struct InnerGammaIteration
    max_sweeps::Int
    tol::Float64
    omega0::Float64
    omega_min::Float64
    omega_max::Float64
    aitken::Bool
    outer_rlx::Float64
    wake_coupled::Bool
    unsteady_shedcrit::Float64
    shed_starting::Bool
    sigmafactor::Float64
    overwrite_sigma::Union{Nothing,Float64}
    omit_shedding::Vector{Int}
    history::Vector{NTuple{5,Float64}}   # (nt, sweeps, final residual, last omega, max |dGamma| change)
end

function load_inner_gamma_config(fluid_path::AbstractString)
    fluid = load_simple_yaml(fluid_path)
    return (
        sweeps = as_int(fluid, "inner_gamma_iterations", 0),
        tol = as_float(fluid, "inner_gamma_tolerance", 1.0e-6),
        omega0 = as_float(fluid, "inner_gamma_omega0", 0.5),
        omega_min = as_float(fluid, "inner_gamma_omega_min", 0.05),
        omega_max = as_float(fluid, "inner_gamma_omega_max", 1.0),
        aitken = as_bool(fluid, "inner_gamma_aitken", true),
    )
end

function _scratch_field(pfield::vpm.ParticleField, maxp::Int)
    R = eltype(pfield.particles)
    return vpm.ParticleField(maxp, R;
        formulation=pfield.formulation, viscous=pfield.viscous,
        kernel=pfield.kernel, UJ=vpm.UJ_direct, Uinf=pfield.Uinf,
        relaxation=pfield.relaxation, integration=pfield.integration,
        transposed=pfield.transposed)
end

function _clear_field!(pf::vpm.ParticleField)
    for i in vpm.get_np(pf):-1:1
        vpm.remove_particle(pf, i)
    end
    return pf
end

function uns.solve(self::uns.Simulation{V, M, R}, Vinf::Function,
                   pfield::vpm.ParticleField, wake_coupled::Bool,
                   dt::Real, it::InnerGammaIteration, sigma_vlm::Real, sigma_rotor::Real,
                   rho::Real, speedofsound, staticpfield::vpm.ParticleField,
                   hubtiploss_correction; optargs...
                   ) where {V<:uns.UVLMVehicle, M<:uns.AbstractManeuver, R}

    # FLOWUnsteady's own step without relaxation: VPM velocity on the lifting
    # line, VLM solve -> explicit Gamma^0.
    uns.solve(self, Vinf, pfield, wake_coupled, dt, -1.0, sigma_vlm, sigma_rotor,
              rho, speedofsound, staticpfield, hubtiploss_correction; optargs...)

    # Step 0 sheds no unsteady wake; nothing to iterate.
    self.nt == 0 && return nothing

    vhcl = self.vehicle
    sys = vhcl.vlm_system
    t = self.t
    m = vlm.get_m(sys)
    gamma_prev = Float64.(uns._get_prev_vlm_system(vhcl).sol["Gamma"])
    vvpm_base = [copy(v) for v in sys.sol["Vvpm"]]
    xcp = uns._get_Xs(sys, "CP"; t=t)
    scratch = _scratch_field(pfield, 4 * m + 16)
    extra = it.wake_coupled ? uns._extraVinf2 : uns._extraVinf1

    g = Float64.(sys.sol["Gamma"])
    g0 = copy(g)
    r_prev = Float64[]
    omega = it.omega0
    res = NaN
    sweeps = 0
    for k in 1:it.max_sweeps
        sweeps = k
        vlm._addsolution(sys, "Gamma", copy(g))
        _clear_field!(scratch)
        uns.shed_wake(vhcl, Vinf, scratch, dt, self.nt; t=t,
                      unsteady_shedcrit=it.unsteady_shedcrit,
                      shed_starting=it.shed_starting,
                      p_per_step=1, sigmafactor=it.sigmafactor,
                      overwrite_sigma=it.overwrite_sigma,
                      omit_shedding=it.omit_shedding)
        vnew = vpm.get_np(scratch) == 0 ? [zeros(3) for _ in 1:m] :
               uns.Vvpm_on_Xs(scratch, xcp; dt=dt)
        vlm._addsolution(sys, "Vvpm", [vvpm_base[i] .+ vnew[i] for i in 1:m]; t=t)
        if it.wake_coupled
            vlm.solve(sys, Vinf; t=t, extraVinf=extra, keep_sol=true, vortexsheet=(X, t) -> zeros(3))
        else
            vlm.solve(sys, Vinf; t=t, extraVinf=extra, keep_sol=true)
        end
        g_tilde = Float64.(sys.sol["Gamma"])
        r = g_tilde .- g
        if it.aitken && !isempty(r_prev)
            dr = r .- r_prev
            den = dot(dr, dr)
            if den > 0
                omega = clamp(-omega * dot(r_prev, dr) / den, it.omega_min, it.omega_max)
            end
        end
        g = g .+ omega .* r
        r_prev = r
        res = norm(r) / max(norm(g), eps())
        res < it.tol && break
    end

    # Restore the VPM velocity of the real field (force path unchanged).
    vlm._addsolution(sys, "Vvpm", vvpm_base; t=t)
    _clear_field!(scratch)
    if 0 < it.outer_rlx < 1
        g = it.outer_rlx .* g .+ (1 - it.outer_rlx) .* gamma_prev
    end
    vlm._addsolution(sys, "Gamma", g)
    push!(it.history, (Float64(self.nt), Float64(sweeps), res, omega, maximum(abs.(g .- g0); init=0.0)))
    return nothing
end

function write_inner_gamma_history(path::AbstractString, it::InnerGammaIteration, dt::Real)
    open(path, "w") do io
        println(io, "step,time_s,sweeps,relative_residual,aitken_omega,max_abs_gamma_change_from_explicit")
        for (nt, sw, res, om, dg) in it.history
            println(io, "$(Int(nt)),$(nt * dt),$(Int(sw)),$(res),$(om),$(dg)")
        end
    end
    return path
end

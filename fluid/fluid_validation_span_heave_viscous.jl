using Sockets
using JSON
using LinearAlgebra
import FLOWUnsteady as uns
import FLOWVLM as vlm
import FLOWVPM as vpm
using Dates
using Statistics

include(joinpath(@__DIR__, "src", "force_utils.jl"))
# F2: structural geometry is applied after FLOWUnsteady's prev-state snapshot,
# so that Vkin = -(X^{n+1}-X^n)/dt reaches the no-penetration condition.
include(joinpath(@__DIR__, "src", "kinematic_hook.jl"))

env_flag(name, default) = lowercase(strip(get(ENV, name, default))) in ("1", "true", "yes", "on")

# Heathcote, Wang & Gursul (2008) heave: kG = 2*pi*f*c/(2U) -> f = kG*U/(pi*c).
# The same VALIDATION_KG is read by the validation solid (which imposes the
# heave as its root Dirichlet condition); the fluid only reports it (F19).
VALIDATION_KG = parse(Float64, get(ENV, "VALIDATION_KG", "1.82"))
VALIDATION_HEAVE_AMP = parse(Float64, get(ENV, "VALIDATION_HEAVE_AMP", "0.175"))  # a_root/c

function wing_maneuver(;
    disp_plot=true,
    vehicle_velocity::Real=0.30,
    angle_of_attack::Real=0.0,
    chord::Real=0.1)

    kG = VALIDATION_KG

    freq = kG * vehicle_velocity / (π * chord)

    a_root = VALIDATION_HEAVE_AMP * chord

    println("Validation kG        = $kG")
    println("Validation frequency = $freq Hz (heave imposed by the solid root BC)")
    println("Root amplitude       = $a_root m")

    # The maneuver is inactive (Simulation Vref = 0): the free stream comes from
    # Vinf and the heave comes from the solid geometry through the kinematic hook.
    vehicle_velocity_func(t) = [vehicle_velocity, 0.0, 0.0]

    # No pitching rotation
    vehicle_angle_func(t) = [
        0.0,
        angle_of_attack,
        0.0
    ]

    wing_angles = ()

    rotor_rpms = ()

    maneuver = uns.KinematicManeuver(
        wing_angles,
        rotor_rpms,
        vehicle_velocity_func,
        vehicle_angle_func
    )

    if disp_plot
        uns.plot_maneuver(maneuver)
    end

    return maneuver
end


# S13: FLOWVLM's core_rad = 1e-9 m^4 is added to |r1 x r2|^2. At this model scale
# (c = 0.1 m, panel width 3.75 mm) that weakens the nearest trailing leg by ~4.8%.
# Off by default (FLOWVLM default and the MMS path); FLUID_VLM_REGULARIZE=1 restores it.
vlm.VLMSolver._regularize(env_flag("FLUID_VLM_REGULARIZE", "0"))

function vlm.VLMSolver._V_AB(A::Vector{<:vlm.VLMSolver.FWrap}, B, C, gamma; ign_col::Bool=false)
    r0 = B - A
    r1 = C - A
    r2 = C - B
    crss = LinearAlgebra.cross(r1, r2)
    magsqr = LinearAlgebra.dot(crss, crss) + (vlm.VLMSolver.regularize ? vlm.VLMSolver.core_rad : 0)

    TF = gamma === nothing ? promote_type(eltype(A), eltype(B), eltype(C)) :
                             promote_type(eltype(A), eltype(B), eltype(C), typeof(gamma))

    if vlm.VLMSolver._check_collinear(magsqr / LinearAlgebra.norm(r0), vlm.VLMSolver.col_crit; ign_col=ign_col)
        return zeros(TF, 3)
    end

    F1 = crss / magsqr
    aux = r1 / sqrt(LinearAlgebra.dot(r1, r1)) - r2 / sqrt(LinearAlgebra.dot(r2, r2))
    F2 = LinearAlgebra.dot(r0, aux)

    if vlm.VLMSolver.blobify
        F1 *= vlm.VLMSolver.gw(LinearAlgebra.norm(crss) / LinearAlgebra.norm(r0), vlm.VLMSolver.smoothing_rad)
    end

    return gamma === nothing ? (F1 * F2) : ((gamma / 4 / pi) * F1 * F2)
end

function vlm.VLMSolver._V_Ainf_out(A::Vector{<:vlm.VLMSolver.FWrap},
                                   infD::Vector{<:vlm.VLMSolver.FWrap}, C, gamma;
                                   ign_col::Bool=false)
    AC = C - A
    unitinfD = infD / sqrt(LinearAlgebra.dot(infD, infD))
    AAp = LinearAlgebra.dot(unitinfD, AC) * unitinfD
    Ap = AAp + A

    boundAAp = vlm.VLMSolver._V_AB(A, Ap, C, gamma; ign_col=ign_col)

    ApC = C - Ap
    crss = LinearAlgebra.cross(infD, ApC)
    mag = sqrt(LinearAlgebra.dot(crss, crss) + (vlm.VLMSolver.regularize ? vlm.VLMSolver.core_rad : 0))

    TF = gamma === nothing ? promote_type(eltype(A), eltype(infD), eltype(C)) :
                             promote_type(eltype(A), eltype(infD), eltype(C), typeof(gamma))

    if vlm.VLMSolver._check_collinear(mag, vlm.VLMSolver.col_crit; ign_col=ign_col)
        return zeros(TF, 3)
    end

    h = mag / sqrt(LinearAlgebra.dot(infD, infD))
    n = crss / mag
    F = n / h

    if vlm.VLMSolver.blobify
        F *= vlm.VLMSolver.gw(h, vlm.VLMSolver.smoothing_rad)
    end

    return gamma === nothing ? (F + boundAAp) : ((gamma / 4 / pi) * F + boundAAp)
end


# ---------------------------------- CONFIG ----------------------------------
AOA = parse(Float64, get(ENV, "FLUID_AOA_DEG", "0.0"))
magVinf = parse(Float64, get(ENV, "FLUID_VINF", "0.30"))
rho = parse(Float64, get(ENV, "FLUID_RHO", "998"))
DEBUG_IO = lowercase(get(ENV, "COUPLING_DEBUG_IO", "0")) ∉ ("0", "false", "no")

nu = parse(Float64, get(ENV, "FLUID_NU", "1.0e-6"))

# Match solid coordinate system: x=chord, y=span, z=normal displacement.
span = parse(Float64, get(ENV, "WING_SPAN", "0.3"))
root_chord = parse(Float64, get(ENV, "WING_ROOT_CHORD", "0.1"))
tip_chord = parse(Float64, get(ENV, "WING_TIP_CHORD", "0.1"))
leading_edge_sweep = parse(Float64, get(ENV, "WING_X_TIP", "0.0"))

b = span
ar = span / tip_chord
tr = tip_chord / root_chord
twist_root = 0.0
twist_tip = 0.0
gamma = 0.0

# Keep fluid spanwise discretization aligned with coupling payload by default.
comm_n_span = parse(Int, get(ENV, "COUPLING_NSPAN_COMM", "80"))
n_span = parse(Int, get(ENV, "FLUID_N_SPAN", string(comm_n_span)))
span_sampling_mode = lowercase(strip(get(ENV, "COUPLING_SPAN_SAMPLING", "node-stride")))
solid_ny_for_sampling = parse(Int, get(ENV, "SOLID_NY", "240"))
custom_span_stride_raw = get(ENV, "COUPLING_SPAN_STRIDE", "")

ttot = parse(Float64, get(ENV, "COUPLING_TTOT", "15"))
nsteps = parse(Int, get(ENV, "COUPLING_NSTEPS", "3000"))
dt = ttot / nsteps

p_per_step = parse(Int, get(ENV, "FLUID_P_PER_STEP", "1"))
lambda_vpm = 2.0
sigma_vpm_overwrite = lambda_vpm * magVinf * dt / max(p_per_step, 1)
sigma_vlm_solver = -1
sigma_vlm_surf = 0.005 * b
shed_starting = true
use_unsteady_shedding = true
# N1: FLOWUnsteady's VLM2VPM sheds trailing particles when crit <= 0 and the
# spanwise (unsteady, dGamma) and starting particles only when crit > 0. It is
# called twice per step (pre-solve with -1, post-solve with this value), so 0.0
# shed the trailing wake twice and never shed dGamma (no Kelvin wake, no
# Wagner/Theodorsen lag, ~10% lift loss). A tiny positive value sheds each once.
unsteady_shedcrit = parse(Float64, get(ENV, "FLUID_UNSTEADY_SHEDCRIT", "1.0e-10"))
if use_unsteady_shedding && unsteady_shedcrit <= 0
    @warn "FLUID_UNSTEADY_SHEDCRIT=$(unsteady_shedcrit) <= 0: FLOWUnsteady re-sheds the " *
          "trailing wake and never sheds the dGamma (Kelvin) wake. Only for reproducing legacy runs."
end
# Gamma under-relaxation: an IIR filter G_n = r G* + (1-r) G_{n-1}, with lag
# atan((1-r) sin(w dt)/(1-(1-r) cos(w dt))) and gain r/|1-(1-r)e^{-i w dt}|.
# -1 disables it. At the validation step (U dt/c = 0.015, kG 1.82, rigid
# heave a/c = 0.175, wake-coupled, shedcrit 1e-10) r = -1 DIVERGES within ~30
# steps (step-to-step sawtooth in Gamma); r = 0.85 ran 2 periods but with a
# growing sawtooth (0.0072 vs 0.0042 at r = 0.7); r = 0.7 is stable with a lag
# of 1.34 deg / gain 0.9991 at kG 1.82 (0.35, the old value: 5.77 deg / 0.992).
# See review/changes_validation.md section 3.5.
vlm_rlx = parse(Float64, get(ENV, "FLUID_VLM_RLX", "0.7"))
shed_boundarylayer = lowercase(get(ENV, "FLUID_SHED_BOUNDARYLAYER", "false")) in ("1", "true", "yes")
boundarylayer_prescribed_cd = parse(Float64, get(ENV, "FLUID_BOUNDARYLAYER_CD", "0.1"))
boundarylayer_dipole_width = parse(Float64, get(ENV, "FLUID_BOUNDARYLAYER_D", "0.0"))
if shed_boundarylayer && boundarylayer_dipole_width <= 0
    error("FLUID_SHED_BOUNDARYLAYER requires FLUID_BOUNDARYLAYER_D > 0")
end

# Temporal relaxations are first-order IIR filters in this non-iterated
# (explicit) coupling: they only add lag and amplitude loss, they do not make
# the coupling more accurate. Default 1.0 (off); see review/changes_validation.md.
geom_relax = parse(Float64, get(ENV, "FLUID_GEOM_RELAX", "1.0"))
force_relax = parse(Float64, get(ENV, "FLUID_FORCE_RELAX", "1.0"))
(0 < geom_relax <= 1 && 0 < force_relax <= 1) ||
    error("FLUID_GEOM_RELAX and FLUID_FORCE_RELAX must lie in (0, 1]")

# F2: apply the received structural geometry after FLOWUnsteady's snapshot of
# the previous geometry (kinematic hook). 0 = legacy (immediate apply, Vkin = 0).
defer_geometry = env_flag("FLUID_DEFER_GEOMETRY", "1")

# F10: unsteady (dGamma/dt) force. FLOWUnsteady computes Funs = -rho*dGamma/dt*A*n
# but does not add it to Ftot. "none" (default): KJ only; the non-circulatory
# added mass is carried implicitly by the validation solid (SOLID_ADDED_MASS_FACTOR),
# so adding Funs would double count it. "bernoulli": KJ - Funs (+rho dGamma/dt A n,
# Katz & Plotkin 13.37 sign). "flowunsteady_legacy": KJ + Funs (the previous
# repository add-back, opposite sign to unsteady Bernoulli).
unsteady_force_model = lowercase(strip(get(ENV, "FLUID_UNSTEADY_FORCE_MODEL", "none")))
unsteady_force_sign = unsteady_force_model == "none" ? 0.0 :
                      unsteady_force_model == "bernoulli" ? -1.0 :
                      unsteady_force_model == "flowunsteady_legacy" ? 1.0 :
                      error("FLUID_UNSTEADY_FORCE_MODEL must be none, bernoulli or flowunsteady_legacy")

# VPM settings for this low-speed water case.
vpm_relaxation_name = lowercase(strip(get(ENV, "FLUID_VPM_RELAXATION", "corrected_pedrizzetti")))
vpm_relaxation_scheme = vpm_relaxation_name == "corrected_pedrizzetti" ? vpm.correctedpedrizzetti :
                        vpm_relaxation_name == "pedrizzetti" ? vpm.pedrizzetti :
                        vpm_relaxation_name == "none" ? vpm.norelaxation :
                        error("FLUID_VPM_RELAXATION must be corrected_pedrizzetti, pedrizzetti or none")
fmm_relative_tolerance = parse(Float64, get(ENV, "FLUID_FMM_RTOL", "1.0e-3"))
fmm_absolute_tolerance = parse(Float64, get(ENV, "FLUID_FMM_ATOL", "1.0e-6"))   # U = 0.3 m/s
viscous_model = lowercase(strip(get(ENV, "FLUID_VISCOUS", "corespreading")))
core_spreading_beta = parse(Float64, get(ENV, "FLUID_CORE_SPREADING_BETA", "1.5"))
nsteps_save = parse(Int, get(ENV, "FLUID_NSTEPS_SAVE", "5"))
max_particles_env = parse(Int, get(ENV, "FLUID_MAX_PARTICLES", "400000"))
disp_scale_x = parse(Float64, get(ENV, "FLUID_DISP_SCALE_X", "1.0"))
disp_scale_y = parse(Float64, get(ENV, "FLUID_DISP_SCALE_Y", "1.0"))
disp_scale_z = parse(Float64, get(ENV, "FLUID_DISP_SCALE_Z", "1.0"))
wake_remove_every = parse(Int, get(ENV, "FLUID_WAKE_REMOVE_EVERY", "20"))
wake_sphere_factor = parse(Float64, get(ENV, "FLUID_WAKE_SPHERE_FACTOR", "25.0"))
wake_strength_min_factor = parse(Float64, get(ENV, "FLUID_WAKE_STRENGTH_MIN_FACTOR", "1.0e-6"))
wake_strength_max_factor = parse(Float64, get(ENV, "FLUID_WAKE_STRENGTH_MAX_FACTOR", "30.0"))
wake_sigma_min_factor = parse(Float64, get(ENV, "FLUID_WAKE_SIGMA_MIN_FACTOR", "1.0e-3"))
wake_sigma_max_factor = parse(Float64, get(ENV, "FLUID_WAKE_SIGMA_MAX_FACTOR", "50.0"))

# Spanwise-only fluid discretization, CP/BV sampled internally from LE/TE.
eta_cp = 0.75
eta_bv = 0.25

function build_coupling_eta_span(nspan::Int, ny_solid::Int, mode::String)
    nspan < 1 && error("COUPLING_NSPAN_COMM/FLUID_N_SPAN must be >= 1")
    nspan == 1 && return [0.0]

    if mode == "midpoint"
        return [(i - 0.5) / nspan for i in 1:nspan]
    elseif mode == "node-stride"
        stride = max(1, ny_solid ÷ nspan)
        idx = [(i - 1) * stride for i in 1:nspan]
        if length(unique(idx)) < nspan || maximum(idx) > ny_solid
            idx = round.(Int, range(0, max(ny_solid - 1, 0); length=nspan))
        end
        return [idx_i / max(float(ny_solid), 1.0) for idx_i in idx]
    elseif mode == "custom-stride"
        isempty(custom_span_stride_raw) &&
            error("COUPLING_SPAN_SAMPLING=custom-stride requires COUPLING_SPAN_STRIDE")
        stride = parse(Int, custom_span_stride_raw)
        stride < 1 && error("COUPLING_SPAN_STRIDE must be >= 1")
        last_idx = (nspan - 1) * stride
        last_idx > ny_solid && error(
            "Unsafe custom span stride: " *
            "(COUPLING_NSPAN_COMM-1)*COUPLING_SPAN_STRIDE = $(last_idx) " *
            "exceeds SOLID_NY = $(ny_solid). Reduce stride/stations or increase SOLID_NY."
        )
        return [((i - 1) * stride) / max(float(ny_solid), 1.0) for i in 1:nspan]
    elseif mode == "linspace"
        return [(i - 1) / nspan for i in 1:nspan]
    end

    error("Unsupported COUPLING_SPAN_SAMPLING=$(mode)")
end

function assert_eta_close(name::String, a::Vector{Float64}, b::Vector{Float64}; tol=1.0e-10)
    length(a) == length(b) || error("$(name) length mismatch: $(length(a)) vs $(length(b))")
    err = maximum(abs.(a .- b))
    err <= tol || error(
        "$(name) mismatch for COUPLING_SPAN_SAMPLING=$(span_sampling_mode): " *
        "max |eta_a-eta_b| = $(err). The fluid VLM station locations must match " *
        "the coupling eta grid; otherwise forces are labeled at the wrong span stations."
    )
end

freestream_gradient_values = parse.(Float64, split(get(ENV, "FLUID_VINF_GRADIENT", "0,0,0,0,0,0,0,0,0"), ","))
freestream_oscillation = parse.(Float64, split(get(ENV, "FLUID_VINF_OSCILLATION", "0,0,0"), ","))
length(freestream_gradient_values) == 9 || error("FLUID_VINF_GRADIENT must contain 9 comma-separated values")
length(freestream_oscillation) == 3 || error("FLUID_VINF_OSCILLATION must contain 3 comma-separated values")
freestream_gradient = permutedims(reshape(freestream_gradient_values, 3, 3))
freestream_reference = parse.(Float64, split(get(ENV, "FLUID_VINF_REFERENCE", "0,0,0"), ","))
length(freestream_reference) == 3 || error("FLUID_VINF_REFERENCE must contain 3 comma-separated values")
freestream_frequency = parse(Float64, get(ENV, "FLUID_VINF_FREQUENCY_HZ", "0"))
freestream_phase = deg2rad(parse(Float64, get(ENV, "FLUID_VINF_PHASE_DEG", "0")))
freestream_base = magVinf * [cosd(AOA), 0.0, sind(AOA)]
Vinf(X, t) = freestream_base + freestream_gradient * (X .- freestream_reference) +
             freestream_oscillation .* sin(2pi * freestream_frequency * t + freestream_phase)
if any(x -> !iszero(x), freestream_gradient)
    @warn "Spatial freestream gradient is active at aerodynamic points, but FLOWVPM wake advection samples Uinf at one reference point and cannot resolve spatial gradients."
end

println(
    "Fluid v9 config: AoA=$(AOA) deg, U=$(magVinf) m/s, rho=$(rho), nu=$(nu), span=$(span), " *
    "n_span=$(n_span), nsteps=$(nsteps), dt=$(dt), p_per_step=$(p_per_step)"
)

# -------------------------------- GEOMETRY ----------------------------------
# (defined before first use; it was defined after its first call at the old
# line 291, so the committed driver stopped with UndefVarError before running)
function ensure_gamma!(wing, m)
    if !haskey(wing.sol, "Gamma") || length(wing.sol["Gamma"]) != m
        wing.sol["Gamma"] = zeros(m)
    end
end

function chord_length_twist(xl, zl, xt, zt)
    dx = xt - xl
    dz = zt - zl
    c = sqrt(dx * dx + dz * dz)
    twist = atan(-dz, dx) * 180 / pi
    return c, twist
end

function make_cantilever_template(span, c_root, c_tip, x_tip, z_tip, twist_root, twist_tip, nspan)
    wing = vlm.Wing(0.0, 0.0, 0.0, c_root, twist_root)
    vlm.addchord(wing, x_tip, span, z_tip, c_tip, twist_tip, nspan; r=1.0)
    return wing
end

wing = make_cantilever_template(
    span, root_chord, tip_chord, leading_edge_sweep, 0.0, twist_root, twist_tip, n_span
)
wing_ref = deepcopy(wing)
section_polar = strip(get(ENV, "FLUID_SECTION_POLAR", ""))
section_polar_path = strip(get(ENV, "FLUID_SECTION_POLAR_PATH", ""))
parasitic_args = isempty(section_polar_path) ? () : (read_path=section_polar_path,)
aerodynamic_force_calculator = uns.generate_calc_aerodynamicforce(
    add_parasiticdrag=!isempty(section_polar),
    airfoilpolar=section_polar,
    parasiticdrag_args=parasitic_args,
)

system = vlm.WingSystem()
vlm.addwing(system, "Wing", wing)
ensure_gamma!(system, vlm.get_m(system))
previous_force_system = Ref(deepcopy(system))
vehicle = uns.VLMVehicle(system; vlm_system=system, wake_system=system)

# Vvehicle(t) = zeros(3)
# anglevehicle(t) = zeros(3)
# maneuver = uns.KinematicManeuver((), (), Vvehicle, anglevehicle)

maneuver = wing_maneuver(
    disp_plot=false,
    vehicle_velocity=magVinf,
    angle_of_attack=AOA,
    chord=root_chord
)

simulation = uns.Simulation(
    vehicle, maneuver, 0.0, 0.0, ttot;
    Vinit=zeros(3), Winit=zeros(3)
)

repo_root = normpath(joinpath(@__DIR__, ".."))
# F19/F24: one case directory per (plate, kG); the solid and coupling.py derive
# theirs from the same variables (VALIDATION_OUT_DIR overrides all three).
validation_plate = lowercase(strip(get(ENV, "VALIDATION_PLATE", "flexible")))
validation_out_dir = let d = strip(get(ENV, "VALIDATION_OUT_DIR", ""))
    isempty(d) ? joinpath(repo_root, "results", "heathcote_validation",
                          "$(validation_plate)_kG$(round(VALIDATION_KG; digits=2))") : d
end
save_path = normpath(joinpath(validation_out_dir, "fluid"))
run_name = "fluid_val_2"
mkpath(save_path)

max_particles = max_particles_env
omit_shedding_rows = Int[]

rmv_strength = 2 * 2 / max(p_per_step, 1) * dt / (1 / 12)
minmaxGamma = rmv_strength .* [wake_strength_min_factor, wake_strength_max_factor]
wake_treatment_strength = uns.remove_particles_strength(
    minmaxGamma[1]^2, minmaxGamma[2]^2; every_nsteps=max(wake_remove_every, 1)
)

minmaxsigma = sigma_vpm_overwrite .* [wake_sigma_min_factor, wake_sigma_max_factor]
wake_treatment_sigma = uns.remove_particles_sigma(
    minmaxsigma[1], minmaxsigma[2]; every_nsteps=max(wake_remove_every, 1)
)

wake_treatment_sphere = uns.remove_particles_sphere(
    (wake_sphere_factor * root_chord)^2, 1; Xoff=[0.5 * b, 0.0, 0.0]
)

wake_treatment = uns.concatenate(
    wake_treatment_sphere,
    wake_treatment_strength,
    wake_treatment_sigma
)

vpm_fmm_settings = vpm.FMM(
    p=4,
    ncrit=50,
    theta=0.4,
    shrink_recenter=true,
    relative_tolerance=fmm_relative_tolerance,
    # S16: 1e-3 m/s was 0.33% of U = 0.3 m/s; the plunge-induced velocities
    # that now drive the loads are of the same order, so use ~1e-6.
    absolute_tolerance=fmm_absolute_tolerance,
    autotune_p=true,
    autotune_ncrit=true,
    autotune_reg_error=false,
    default_rho_over_sigma=1.0,
    min_ncrit=3
)

# Viscous scheme ------------------------------------------------------
# F62: CoreSpreading's third argument is the zeta (vorticity-approximation)
# FUNCTION called at each core-size reset; the previous code passed 1.0, which
# fails at the first reset (t ~ 5.6 s here with beta = 1.5). The installed
# FastMultipole needs the explicit-flag tree build, so this is a copy of the
# production adapter production_zeta_fmm_compat! (fluid/src/mms_rk3.jl), kept
# local so the validation driver does not depend on the production sources.
function validation_zeta_fmm!(pfield)
    vpm.get_np(pfield) == 0 && return nothing
    options = pfield.fmm
    leaf_size = vpm.FastMultipole.SVector{1,Int}((Int(options.ncrit),))
    shrink_recenter = options.shrink_recenter
    acceptance = options.theta
    zeta = pfield.kernel.zeta
    for particle in vpm.iterator(pfield)
        vpm.get_J(particle)[1:3] .= 0
    end
    tree = vpm.FastMultipole.Tree((pfield,), false; leaf_size, shrink_recenter)
    _, direct_list = vpm.FastMultipole.build_interaction_lists(
        tree.branches, tree.branches, leaf_size, acceptance, false, true, true
    )
    sort_index = tree.sort_index_list[1]
    for (i_target, i_source) in direct_list
        target_branch, source_branch = tree.branches[i_target], tree.branches[i_source]
        for i_source_particle in source_branch.bodies_index[1]
            source_particle = vpm.get_particle(pfield, sort_index[i_source_particle])
            source_x = vpm.get_X(source_particle)
            for i_target_particle in target_branch.bodies_index[1]
                target_particle = vpm.get_particle(pfield, sort_index[i_target_particle])
                target_x = vpm.get_X(target_particle)
                dx = source_x[1] - target_x[1]
                dy = source_x[2] - target_x[2]
                dz = source_x[3] - target_x[3]
                r = sqrt(dx * dx + dy * dy + dz * dz)
                target_sigma = vpm.get_sigma(target_particle)[]
                zeta_sigma = zeta(r / target_sigma) / target_sigma^3
                target_gamma = vpm.get_Gamma(target_particle)
                J = vpm.get_J(source_particle)
                J[1] += target_gamma[1] * zeta_sigma
                J[2] += target_gamma[2] * zeta_sigma
                J[3] += target_gamma[3] * zeta_sigma
            end
        end
    end
    return nothing
end

vpm_viscous = viscous_model == "corespreading" ?
              vpm.CoreSpreading(nu, sigma_vpm_overwrite, validation_zeta_fmm!; beta=core_spreading_beta) :
              viscous_model == "inviscid" ? vpm.Inviscid() :
              error("FLUID_VISCOUS must be corespreading or inviscid")

println(
    "Shedding config v9: spanwise-only wing, n_span=$(n_span), " *
    "shed_boundarylayer=$(shed_boundarylayer), " *
    "omit_shedding rows=$(length(omit_shedding_rows)), wake_sphere_factor=$(wake_sphere_factor), " *
    "wake_remove_every=$(wake_remove_every), " *
    "wake_strength_factors=($(wake_strength_min_factor),$(wake_strength_max_factor)), " *
    "wake_sigma_factors=($(wake_sigma_min_factor),$(wake_sigma_max_factor))"
)
println(
    "Validation physics: defer_geometry(F2)=$(defer_geometry), unsteady_shedcrit=$(unsteady_shedcrit), " *
    "vlm_rlx=$(vlm_rlx), geom_relax=$(geom_relax), force_relax=$(force_relax), " *
    "unsteady_force_model=$(unsteady_force_model), vlm_regularize=$(vlm.VLMSolver.regularize), " *
    "vpm_relaxation=$(vpm_relaxation_name), fmm_tol=($(fmm_relative_tolerance),$(fmm_absolute_tolerance)), " *
    "viscous=$(viscous_model), core_spreading_beta=$(core_spreading_beta)"
)


# ---------------------------- COUPLING HELPERS ------------------------------
function update_geometry_absolute_spanwise!(wing, wing_ref, u_cp, u_vortex, u_le, u_te)
    m = vlm.get_m(wing)
    @assert size(u_cp) == (m, 3)
    @assert size(u_vortex) == (m, 3)
    @assert size(u_le) == (m, 3)
    @assert size(u_te) == (m, 3)

    for i in 1:m
        wing._xm[i] = wing_ref._xm[i] + u_cp[i, 1]
        wing._ym[i] = wing_ref._ym[i] + u_cp[i, 2]
        wing._zm[i] = wing_ref._zm[i] + u_cp[i, 3]
    end

    for i in 1:(m + 1)
        idx = min(i, m)
        wing._xn[i] = wing_ref._xn[i] + u_vortex[idx, 1]
        wing._yn[i] = wing_ref._yn[i] + u_vortex[idx, 2]
        wing._zn[i] = wing_ref._zn[i] + u_vortex[idx, 3]
    end

    nch = length(wing._xlwingdcr)
    for i in 1:nch
        idx = min(i, m)
        wing._xlwingdcr[i] = wing_ref._xlwingdcr[i] + u_le[idx, 1]
        wing._zlwingdcr[i] = wing_ref._zlwingdcr[i] + u_le[idx, 3]
        wing._xtwingdcr[i] = wing_ref._xtwingdcr[i] + u_te[idx, 1]
        wing._ztwingdcr[i] = wing_ref._ztwingdcr[i] + u_te[idx, 3]
        wing._ywingdcr[i] = wing_ref._ywingdcr[i] + 0.5 * (u_le[idx, 2] + u_te[idx, 2])
    end

    wing._HSs = nothing
end

function read_json_line(sock::TCPSocket, tag::String)
    line = try
        readline(sock)
    catch err
        if err isa EOFError
            error("$tag: coupling socket closed")
        end
        rethrow(err)
    end
    s = String(line)
    isempty(strip(s)) && error("$tag: received empty line from coupling")
    return JSON.parse(s)
end

uniform_eta(n::Int) = n <= 1 ? [0.0] : collect(range(0.0, 1.0; length=n))

function interp_profile(eta_src::Vector{Float64}, vals::Matrix{Float64}, eta::Float64)
    n = length(eta_src)
    n == 1 && return copy(vals[1, :])

    e = clamp(eta, eta_src[1], eta_src[end])
    j = searchsortedlast(eta_src, e)
    if j <= 0
        return copy(vals[1, :])
    elseif j >= n
        return copy(vals[end, :])
    end

    e0 = eta_src[j]
    e1 = eta_src[j + 1]
    w = (e - e0) / max(e1 - e0, eps(Float64))
    return (1 - w) .* vals[j, :] .+ w .* vals[j + 1, :]
end

function decode_vector_payload(msg, key::String; allow_missing::Bool=false)
    if !haskey(msg, key)
        allow_missing && return zeros(Float64, 0, 0, 3), Float64[], Float64[]
        error("Payload missing key \"$key\"")
    end

    raw = msg[key]
    nraw = length(raw)
    if nraw == 0
        allow_missing && return zeros(Float64, 0, 0, 3), Float64[], Float64[]
        error("Received empty payload array for key \"$key\"")
    end

    vals = zeros(Float64, nraw, 3)
    for i in 1:nraw
        vals[i, 1] = Float64(raw[i][1])
        vals[i, 2] = Float64(raw[i][2])
        vals[i, 3] = Float64(raw[i][3])
    end

    n_span_in = haskey(msg, "n_span") ? Int(msg["n_span"]) : nraw
    n_chord_in = haskey(msg, "n_chord") ? Int(msg["n_chord"]) : 1
    if n_span_in < 1 || n_chord_in < 1 || n_span_in * n_chord_in != nraw
        eta_span = uniform_eta(nraw)
        eta_chord = [0.0]
        grid = reshape(copy(vals), nraw, 1, 3)
        return grid, eta_span, eta_chord
    end

    eta_span = haskey(msg, "eta_span") && length(msg["eta_span"]) == n_span_in ?
               Float64.(msg["eta_span"]) : uniform_eta(n_span_in)
    eta_chord = haskey(msg, "eta_chord") && length(msg["eta_chord"]) == n_chord_in ?
                Float64.(msg["eta_chord"]) : uniform_eta(n_chord_in)

    p_s = sortperm(eta_span)
    p_c = sortperm(eta_chord)
    eta_span = eta_span[p_s]
    eta_chord = eta_chord[p_c]

    indexing = haskey(msg, "indexing") ? String(msg["indexing"]) : "span-major"
    grid = zeros(Float64, n_span_in, n_chord_in, 3)

    idx = 1
    if indexing == "span-major"
        for i in 1:n_span_in
            for j in 1:n_chord_in
                grid[i, j, :] .= vals[idx, :]
                idx += 1
            end
        end
    elseif indexing == "chord-major"
        for j in 1:n_chord_in
            for i in 1:n_span_in
                grid[i, j, :] .= vals[idx, :]
                idx += 1
            end
        end
    else
        @warn "Unknown indexing='$indexing' for key '$key'; defaulting to span-major"
        for i in 1:n_span_in
            for j in 1:n_chord_in
                grid[i, j, :] .= vals[idx, :]
                idx += 1
            end
        end
    end

    sorted_grid = similar(grid)
    for i in 1:n_span_in, j in 1:n_chord_in
        sorted_grid[i, j, :] .= grid[p_s[i], p_c[j], :]
    end

    return sorted_grid, eta_span, eta_chord
end

function sample_span_chord(grid::Array{Float64, 3}, eta_span_src::Vector{Float64}, eta_chord_src::Vector{Float64},
                           eta_span_dst::Vector{Float64}, eta_chord_q::Float64)
    if size(grid, 1) == 0
        return zeros(Float64, length(eta_span_dst), 3)
    end

    ns = size(grid, 1)
    tmp = zeros(Float64, ns, 3)
    for i in 1:ns
        vals = reshape(grid[i, :, :], size(grid, 2), 3)
        tmp[i, :] .= interp_profile(eta_chord_src, vals, eta_chord_q)
    end

    out = zeros(Float64, length(eta_span_dst), 3)
    for i in eachindex(eta_span_dst)
        out[i, :] .= interp_profile(eta_span_src, tmp, eta_span_dst[i])
    end
    return out
end

function cross_rows2(a::Matrix{Float64}, b::Matrix{Float64})
    out = zeros(Float64, size(a, 1), 3)
    out[:, 1] .= a[:, 2] .* b[:, 3] .- a[:, 3] .* b[:, 2]
    out[:, 2] .= a[:, 3] .* b[:, 1] .- a[:, 1] .* b[:, 3]
    out[:, 3] .= a[:, 1] .* b[:, 2] .- a[:, 2] .* b[:, 1]
    return out
end


function safe_row_vec(sol::Dict{String, Any}, key::String, i::Int)
    if !haskey(sol, key)
        return nothing
    end
    arr = sol[key]
    if !(arr isa AbstractVector) || i > length(arr)
        return nothing
    end
    v = arr[i]
    if !(v isa AbstractVector) || length(v) < 3
        return nothing
    end
    vv = [Float64(v[1]), Float64(v[2]), Float64(v[3])]
    any(!isfinite, vv) && return nothing
    return vv
end

function fallback_relative_velocity(wing, i::Int, T::Float64)
    Xcp = [wing._xm[i], wing._ym[i], wing._zm[i]]
    Vrel = copy(Vinf(Xcp, T))
    Vind = safe_row_vec(wing.sol, "Vind", i)
    Vvpm = safe_row_vec(wing.sol, "Vvpm", i)
    Vkin = safe_row_vec(wing.sol, "Vkin", i)
    Vind !== nothing && (Vrel .+= Vind)
    Vvpm !== nothing && (Vrel .+= Vvpm)
    Vkin !== nothing && (Vrel .-= Vkin)
    return Vrel
end


# ------------------------------ SOCKET SETUP ---------------------------------
println("Connecting to coupling server...")
sock = connect(get(ENV, "COUPLING_HOST", "127.0.0.1"), parse(Int, get(ENV, "COUPLING_PORT", "9000")))
write(sock, JSON.json(Dict("role" => "fluid")) * "\n")
flush(sock)
println("Fluid connected.")

m_span = vlm.get_m(wing)
ys_ref = [wing_ref._ym[i] for i in 1:m_span]
eta_span_fluid = [clamp(ys_ref[i] / span, 0.0, 1.0) for i in 1:m_span]
eta_span_coupling = build_coupling_eta_span(m_span, solid_ny_for_sampling, span_sampling_mode)
if span_sampling_mode == "custom-stride"
    assert_eta_close("Fluid VLM eta vs custom coupling eta", eta_span_fluid, eta_span_coupling)
end
eta_span_force_payload = span_sampling_mode == "custom-stride" ? eta_span_coupling : eta_span_fluid

# F4: the Kutta-Joukowski force acts on the bound vortex AB, i.e. at 1/4 chord
# (FLOWVLM pn = 0.25); the 3/4-chord control point is only where no-penetration
# is enforced. The force channel is labelled with its application point, and the
# validation solid spreads it around the same chordwise station
# (COUPLING_ETA_FORCE, read by both sides; the solid asserts the label).
eta_force = parse(Float64, get(ENV, "COUPLING_ETA_FORCE", string(eta_bv)))
if abs(eta_force - eta_bv) > 1.0e-12
    @warn "COUPLING_ETA_FORCE=$(eta_force) differs from the bound-vortex station $(eta_bv): " *
          "forces will be applied away from where the KJ force acts (legacy behaviour used 0.75)."
end
eta_chord_force = [eta_force]

u_prev_cp = zeros(Float64, m_span, 3)
u_prev_bv = zeros(Float64, m_span, 3)
u_prev_le = zeros(Float64, m_span, 3)
u_prev_te = zeros(Float64, m_span, 3)
omega_prev_cp = zeros(Float64, m_span, 3)
omega_prev_bv = zeros(Float64, m_span, 3)
omega_prev_le = zeros(Float64, m_span, 3)
omega_prev_te = zeros(Float64, m_span, 3)
forces_prev = zeros(Float64, m_span, 3)

r_vortex_ref = zeros(Float64, m_span, 3)
r_le_ref = zeros(Float64, m_span, 3)
r_te_ref = zeros(Float64, m_span, 3)
for i in 1:m_span
    cp = [wing_ref._xm[i], wing_ref._ym[i], wing_ref._zm[i]]
    r_vortex_ref[i, :] .= [wing_ref._xn[i] - cp[1], wing_ref._yn[i] - cp[2], wing_ref._zn[i] - cp[3]]
    r_le_ref[i, :] .= [wing_ref._xlwingdcr[i] - cp[1], wing_ref._ywingdcr[i] - cp[2], wing_ref._zlwingdcr[i] - cp[3]]
    r_te_ref[i, :] .= [wing_ref._xtwingdcr[i] - cp[1], wing_ref._ywingdcr[i] - cp[2], wing_ref._ztwingdcr[i] - cp[3]]
end

fluid_geom_csv = joinpath(save_path, run_name * "_fluid_cp_le_te_coords.csv")
open(fluid_geom_csv, "w") do io
    println(io, "index,i_span,x_cp,y_cp,z_cp,x_le,y_le,z_le,x_te,y_te,z_te")
    for i in 1:m_span
        println(
            io,
            string(
                i, ",", i, ",",
                wing_ref._xm[i], ",", wing_ref._ym[i], ",", wing_ref._zm[i], ",",
                wing_ref._xlwingdcr[i], ",", wing_ref._ywingdcr[i], ",", wing_ref._zlwingdcr[i], ",",
                wing_ref._xtwingdcr[i], ",", wing_ref._ywingdcr[i], ",", wing_ref._ztwingdcr[i]
            )
        )
    end
end

if DEBUG_IO
    println("Coordinate system check: x=chord, y=span, z=normal")
    println("FLUID first CP/LE/TE = ", [wing_ref._xm[1], wing_ref._ym[1], wing_ref._zm[1]], " / ",
            [wing_ref._xlwingdcr[1], wing_ref._ywingdcr[1], wing_ref._zlwingdcr[1]], " / ",
            [wing_ref._xtwingdcr[1], wing_ref._ywingdcr[1], wing_ref._ztwingdcr[1]])
    println("Saved fluid geometry coordinates: ", fluid_geom_csv)
end

step_hist = Int[]
Ct_history = Float64[]
thrust_history = Float64[]
force_res_hist = Float64[]
geom_res_hist = Float64[]
force_trace_path = joinpath(save_path, run_name * "_force_payload_history.jsonl")
force_trace_io = open(force_trace_path, "w")

# diag_path = joinpath(save_path, run_name * "_fluid_diagnostics.csv")

# diag_io = open(diag_path,"w")

# println(diag_io,
# "Step,Time,
# Particles,
# Lift,Drag,
# ForceNorm,
# Ct,
# GammaMax,GammaMean,
# CPUtime")



using DelimitedFiles

diag_file = joinpath(save_path, run_name * "_fluid_diagnostics.csv")

diag_io = open(diag_file, "w")

# F25: single-line header in the order the rows are written.
println(diag_io,
    "step,time,nParticles,lift,drag,thrust,momentY_rootLE,forceNorm,Ct," *
    "gammaMax,gammaMean,forceIncrement,geomIncrement," *
    "vkinZ_mid,zCP_mid,vkinZ_tip,zCP_tip,liftKJ,liftUnsteady,cpuTime")

# ---------------- VALIDATION HISTORY ----------------
# F26: every quantity is recorded at the start of the callback for step k, i.e.
# at time T with the geometry that was actually used in this step's solve.

time_history = Float64[]
root_history = Float64[]
tip_history  = Float64[]

function extract_le_te_cp_bv(msg, eta_span_dst)
    # Preferred protocol: dedicated LE/TE payloads from solid.
    if haskey(msg, "geometry_le") && haskey(msg, "geometry_te")
        g_le, eta_s_le, eta_c_le = decode_vector_payload(msg, "geometry_le")
        g_te, eta_s_te, eta_c_te = decode_vector_payload(msg, "geometry_te")
        u_le = sample_span_chord(g_le, eta_s_le, eta_c_le, eta_span_dst, 0.0)
        u_te = sample_span_chord(g_te, eta_s_te, eta_c_te, eta_span_dst, 1.0)

        # Reconstruct CP/BV points from communicated edges.
        u_cp = (1 - eta_cp) .* u_le .+ eta_cp .* u_te
        u_bv = (1 - eta_bv) .* u_le .+ eta_bv .* u_te

        return u_le, u_te, u_cp, u_bv, true
    end

    # Backward-compatible protocol: use generic "geometry" payload and sample at needed chord etas.
    g, eta_s, eta_c = decode_vector_payload(msg, "geometry")
    u_le = sample_span_chord(g, eta_s, eta_c, eta_span_dst, 0.0)
    u_te = sample_span_chord(g, eta_s, eta_c, eta_span_dst, 1.0)
    u_cp = sample_span_chord(g, eta_s, eta_c, eta_span_dst, eta_cp)
    u_bv = sample_span_chord(g, eta_s, eta_c, eta_span_dst, eta_bv)
    return u_le, u_te, u_cp, u_bv, false
end

function extract_rotations(msg, eta_span_dst)
    if haskey(msg, "rotation_le") && haskey(msg, "rotation_te")
        r_le, eta_s_le, eta_c_le = decode_vector_payload(msg, "rotation_le")
        r_te, eta_s_te, eta_c_te = decode_vector_payload(msg, "rotation_te")
        omega_le = sample_span_chord(r_le, eta_s_le, eta_c_le, eta_span_dst, 0.0)
        omega_te = sample_span_chord(r_te, eta_s_te, eta_c_te, eta_span_dst, 1.0)
        omega_cp = (1 - eta_cp) .* omega_le .+ eta_cp .* omega_te
        omega_bv = (1 - eta_bv) .* omega_le .+ eta_bv .* omega_te
        return omega_le, omega_te, omega_cp, omega_bv
    end

    rot, eta_s, eta_c = decode_vector_payload(msg, "rotation"; allow_missing=true)
    if size(rot, 1) == 0
        z = zeros(Float64, length(eta_span_dst), 3)
        return z, z, z, z
    end
    omega_le = sample_span_chord(rot, eta_s, eta_c, eta_span_dst, 0.0)
    omega_te = sample_span_chord(rot, eta_s, eta_c, eta_span_dst, 1.0)
    omega_cp = sample_span_chord(rot, eta_s, eta_c, eta_span_dst, eta_cp)
    omega_bv = sample_span_chord(rot, eta_s, eta_c, eta_span_dst, eta_bv)
    return omega_le, omega_te, omega_cp, omega_bv
end

const pending_geometry = Ref{Any}(nothing)

"""Apply the deferred structural geometry (called from the kinematic hook)."""
function apply_pending_geometry!()
    p = pending_geometry[]
    p === nothing && return nothing
    pending_geometry[] = nothing
    update_geometry_absolute_spanwise!(wing, wing_ref, p...)
    ensure_gamma!(wing, m_span)
    return nothing
end

function apply_from_message!(msg; first_step::Bool=false, step::Int=0,
                             defer::Bool=(defer_geometry && !first_step))
    u_le, u_te, u_cp, u_bv, used_edge_payload = extract_le_te_cp_bv(msg, eta_span_fluid)
    omega_le, omega_te, omega_cp, omega_bv = extract_rotations(msg, eta_span_fluid)

    # User-controlled scaling for debug/consistency sweeps.
    u_cp[:, 1] .*= disp_scale_x
    u_cp[:, 2] .*= disp_scale_y
    u_cp[:, 3] .*= disp_scale_z
    u_le[:, 1] .*= disp_scale_x
    u_le[:, 2] .*= disp_scale_y
    u_le[:, 3] .*= disp_scale_z
    u_te[:, 1] .*= disp_scale_x
    u_te[:, 2] .*= disp_scale_y
    u_te[:, 3] .*= disp_scale_z
    u_bv[:, 1] .*= disp_scale_x
    u_bv[:, 2] .*= disp_scale_y
    u_bv[:, 3] .*= disp_scale_z

    # Reconstruct LE/TE/BV from CP when the edge payload is unavailable.
    if !used_edge_payload
        u_le .= u_cp
        u_te .= u_cp
        u_bv .= u_cp
    end

    # F61: relax every geometry point (and rotation) with the same factor. CP and
    # BV are linear in LE/TE, so this equals relaxing the edges and rebuilding
    # CP/BV, and the CP stays on the LE-TE chord line (the old CP-only relaxation
    # created a spurious camber/normal tilt). geom_relax = 1 (default) is a no-op.
    if geom_relax < 1
        g = geom_relax
        u_cp .= g .* u_cp .+ (1 - g) .* u_prev_cp
        u_bv .= g .* u_bv .+ (1 - g) .* u_prev_bv
        u_le .= g .* u_le .+ (1 - g) .* u_prev_le
        u_te .= g .* u_te .+ (1 - g) .* u_prev_te
        omega_cp .= g .* omega_cp .+ (1 - g) .* omega_prev_cp
        omega_bv .= g .* omega_bv .+ (1 - g) .* omega_prev_bv
        omega_le .= g .* omega_le .+ (1 - g) .* omega_prev_le
        omega_te .= g .* omega_te .+ (1 - g) .* omega_prev_te
    end
    # Relaxation history updates when the message arrives.
    u_prev_cp .= u_cp; u_prev_bv .= u_bv; u_prev_le .= u_le; u_prev_te .= u_te
    omega_prev_cp .= omega_cp; omega_prev_bv .= omega_bv
    omega_prev_le .= omega_le; omega_prev_te .= omega_te

    # Rotational correction at each geometry point.
    # CP has no offset from itself; keep direct displacement at CP.
    u_bv = u_bv .+ cross_rows2(omega_bv, r_vortex_ref)
    u_le = u_le .+ cross_rows2(omega_le, r_le_ref)
    u_te = u_te .+ cross_rows2(omega_te, r_te_ref)

    if defer
        # F2: applied by apply_pending_geometry!() from the kinematic hook, right
        # after FLOWUnsteady has snapshotted the geometry used in this step.
        pending_geometry[] = (copy(u_cp), copy(u_bv), copy(u_le), copy(u_te))
    else
        update_geometry_absolute_spanwise!(wing, wing_ref, u_cp, u_bv, u_le, u_te)
        ensure_gamma!(wing, m_span)
    end

    if DEBUG_IO && (first_step || step == 1 || step % 20 == 0)
        println("RECV geometry mode = ", used_edge_payload ? "LE/TE direct" : "legacy geometry->sampled")
        println("RECV first CP/LE/TE = ", vec(u_cp[1, :]), " / ", vec(u_le[1, :]), " / ", vec(u_te[1, :]))
        println("RECV last  CP/LE/TE = ", vec(u_cp[end, :]), " / ", vec(u_le[end, :]), " / ", vec(u_te[end, :]))
    end
end

# Initial geometry
msg0 = read_json_line(sock, "init")
if haskey(msg0, "dt")
    dt_solid = Float64(msg0["dt"])
    rel = abs(dt_solid - dt) / max(abs(dt), 1.0e-16)
    rel > 1.0e-10 && @warn "Solid/fluid dt mismatch at init: solid=$(dt_solid), fluid=$(dt)"
end
if haskey(msg0, "n_span")
    nspan_solid = Int(msg0["n_span"])
    if nspan_solid != m_span
        error("Spanwise mismatch at init: solid n_span=$(nspan_solid), fluid m_span=$(m_span). " *
              "Set FLUID_N_SPAN or COUPLING_NSPAN_COMM consistently.")
    end
end
if span_sampling_mode == "custom-stride" && haskey(msg0, "eta_span") && length(msg0["eta_span"]) == m_span
    eta_span_solid = Float64.(msg0["eta_span"])
    assert_eta_close("Solid eta_span vs fluid coupling eta", eta_span_solid, eta_span_coupling)
end
apply_from_message!(msg0; first_step=true, step=0)   # initial geometry: immediate
defer_geometry && register_kinematic_hook!(vehicle, apply_pending_geometry!)

step_ref = Ref(0)

# Chordwise lever arm of each strip's bound vortex (F4 moment diagnostic).
bv_mid(w, i) = (0.5 * (w._xn[i] + w._xn[i + 1]), 0.5 * (w._zn[i] + w._zn[i + 1]))

function coupling_runtime_function(sim, PFIELD, T, DT; vprintln=(s)->nothing)

    step_cpu = time_ns()

    step_ref[] += 1
    step = step_ref[]

    ensure_gamma!(wing, m_span)
    gamma_w = wing.sol["Gamma"]

    gammaMax = maximum(abs.(gamma_w))
    gammaMean = mean(abs.(gamma_w))

    # F26: displacement record at time T from the geometry used in this solve
    # (with the deferred update the received geometry is not on the wing yet).
    # Root/tip = 3/4-chord point of the y = 0 / y = b chord lines. The fluid
    # geometry carries the displacement sampled at the first/last CP station
    # there (half a panel inboard of the tip), so the solid diagnostics
    # (Root_Uz/Tip_Uz at x = 0.075 m, y = 0 / b) remain the reference for plots.
    root_z = (1 - eta_cp) * wing._zlwingdcr[1] + eta_cp * wing._ztwingdcr[1]
    tip_z = (1 - eta_cp) * wing._zlwingdcr[end] + eta_cp * wing._ztwingdcr[end]
    push!(time_history, T)
    push!(root_history, root_z)
    push!(tip_history, tip_z)

    # Vkin actually seen by the no-penetration condition (F2 diagnostic).
    i_mid = max(1, m_span ÷ 2)
    vk = haskey(system.sol, "Vkin") ? system.sol["Vkin"] : nothing
    vkin_mid = vk === nothing ? NaN : Float64(vk[i_mid][3])
    vkin_tip = vk === nothing ? NaN : Float64(vk[m_span][3])
    zcp_mid = wing._zm[i_mid]
    zcp_tip = wing._zm[m_span]

    geom_res = 0.0

    force_out = Vector{Vector{Float64}}(undef, m_span)
    prev_snapshot = copy(forces_prev)

    ensure_gamma!(system, m_span)
    # F11: seed the previous force system at the first callback, so dGamma/dt
    # and the KJ translational velocity are 0 instead of an impulsive start
    # (prev Gamma = 0 gave a step-1 Funs ~ c/(U dt) times the KJ force).
    if step == 1
        previous_force_system[] = deepcopy(system)
        previous_force_system[].sol["Gamma"] = copy(system.sol["Gamma"])
    end
    ensure_gamma!(previous_force_system[], m_span)
    populate_vpm_force_velocity_fields!(system, PFIELD, DT, T)
    frow_kj = [Float64.(f) for f in aerodynamic_force_calculator(
        system, previous_force_system[], PFIELD, Vinf, DT, rho; t=T
    )]
    length(frow_kj) == m_span || error("FLOWUnsteady force count mismatch: received $(length(frow_kj)), expected $m_span")
    # F10: explicit unsteady-force model (default none).
    f_uns = [zeros(3) for _ in 1:m_span]
    if unsteady_force_sign != 0.0
        fu = get(system.sol, "Funs-vector", nothing)
        fu === nothing && error("FLUID_UNSTEADY_FORCE_MODEL=$(unsteady_force_model) but FLOWUnsteady produced no Funs-vector")
        length(fu) == m_span || error("FLOWUnsteady Funs-vector size mismatch")
        f_uns = [unsteady_force_sign .* Float64.(fu[i]) for i in 1:m_span]
    end
    frow = [frow_kj[i] .+ f_uns[i] for i in 1:m_span]
    # Snapshot (X^k, Gamma^k) for the next step's dGamma/dt and KJ Vtran.
    previous_force_system[] = deepcopy(system)
    previous_force_system[].sol["Gamma"] = copy(system.sol["Gamma"])

    for i in 1:m_span
        γ = gamma_w[i]
        isfinite(γ) || (γ = 0.0)
        gamma_w[i] = γ

        fi = frow[i]
        if !(length(fi) == 3 && all(isfinite, fi))
            error("Non-finite FLOWUnsteady force at span element $i")
        end
        fx_raw, fy_raw, fz_raw = fi[1], fi[2], fi[3]

        fx = force_relax * fx_raw + (1 - force_relax) * forces_prev[i, 1]
        fy = force_relax * fy_raw + (1 - force_relax) * forces_prev[i, 2]
        fz = force_relax * fz_raw + (1 - force_relax) * forces_prev[i, 3]

        forces_prev[i, 1] = fx
        forces_prev[i, 2] = fy
        forces_prev[i, 3] = fz
        force_out[i] = [fx, fy, fz]
    end

    # -------------------------------------------------
    # TOTAL THRUST / MOMENT
    # -------------------------------------------------
    total_thrust = -sum(forces_prev[:, 1])

    Sref = span * root_chord

    q_ref = 0.5 * rho * sum(
        sum(abs2, Vinf([wing._xm[j], wing._ym[j], wing._zm[j]], T)) for j in 1:m_span
    ) / m_span
    Ct = total_thrust / max(q_ref * Sref, 1.0e-16)

    push!(thrust_history, total_thrust)
    push!(Ct_history, Ct)

    # F4: pitching moment about the root leading edge with the force applied at
    # the bound vortex (1/4 chord), where the KJ force acts.
    moment_y = 0.0
    for i in 1:m_span
        xb, zb = bv_mid(wing, i)
        moment_y += zb * force_out[i][1] - xb * force_out[i][3]
    end

    # Shedding health diagnostic (helps catch end-of-run shedding errors).
    np = vpm.get_np(PFIELD)

    if step == 1 || step % 20 == 0 || step == nsteps
        println("Fluid step $step/$nsteps: t=$(round(T; digits=5)) Particles=$np " *
                "Fz=$(round(sum(f[3] for f in force_out); sigdigits=5)) N " *
                "Vkin_z(mid)=$(round(vkin_mid; sigdigits=4))")
    end

    force_mat = reduce(vcat, (reshape(force_out[k], 1, 3) for k in 1:length(force_out)))

    lift = sum(force_mat[:, 3])
    drag = -sum(force_mat[:, 1])
    lift_kj = sum(f[3] for f in frow_kj)
    lift_uns = sum(f[3] for f in f_uns)

    forceNorm = norm(force_mat)

    force_res = norm(force_mat - prev_snapshot) / max(norm(force_mat), 1.0e-16)
    push!(step_hist, step)
    push!(force_res_hist, force_res)

    if step % 10 == 0
        println(
            force_trace_io,
            JSON.json(Dict(
                "step" => step,
                "time" => T,
                "n_span" => m_span,
                "n_chord" => 1,
                "indexing" => "span-major",
                "eta_chord" => eta_chord_force,
                "force" => force_out,
                "force_kj" => frow_kj,
                "force_unsteady" => f_uns,
                "particles" => np,
            )),
        )
        flush(force_trace_io)
    end

    write(sock, JSON.json(Dict(
        "step" => step,
        "time" => T,
        "n_span" => m_span,
        "n_chord" => 1,
        "indexing" => "span-major",
        "dt" => dt,
        "ttot" => ttot,
        "eta_span" => eta_span_force_payload,
        "eta_chord" => eta_chord_force,
        "force" => force_out,
        "unsteady_force_model" => unsteady_force_model,
    )) * "\n")
    flush(sock)

    if step < nsteps
        msg = read_json_line(sock, "step $step")
        if haskey(msg, "dt")
            dt_solid = Float64(msg["dt"])
            rel = abs(dt_solid - dt) / max(abs(dt), 1.0e-16)
            if rel > 1.0e-10 && (step == 1 || step % 20 == 0)
                @warn "Solid/fluid dt mismatch at step $step: solid=$(dt_solid), fluid=$(dt)"
            end
        end
        u_prev_snapshot = copy(u_prev_cp)
        apply_from_message!(msg; first_step=false, step=step)

        geom_res = norm(u_prev_cp - u_prev_snapshot) / max(norm(u_prev_cp), 1.0e-16)
        push!(geom_res_hist, geom_res)
    end

    cpu_time = (time_ns() - step_cpu) / 1e9

    println(diag_io, join((
        step, T, np, lift, drag, total_thrust, moment_y, forceNorm, Ct,
        gammaMax, gammaMean, force_res, geom_res,
        vkin_mid, zcp_mid, vkin_tip, zcp_tip, lift_kj, lift_uns, cpu_time,
    ), ","))

    flush(diag_io)
    return step >= nsteps
end

runtime_pipeline = uns.concatenate(wake_treatment, coupling_runtime_function)

# Run metadata (F19): everything needed to reproduce / normalise this case.
open(joinpath(save_path, "fluid_metadata.json"), "w") do io
    JSON.print(io, Dict(
        "kG" => VALIDATION_KG,
        "frequency_hz" => VALIDATION_KG * magVinf / (π * root_chord),
        "heave_amplitude_over_chord" => VALIDATION_HEAVE_AMP,
        "U" => magVinf, "rho" => rho, "nu" => nu, "aoa_deg" => AOA,
        "span" => span, "root_chord" => root_chord, "tip_chord" => tip_chord,
        "n_span" => n_span, "ttot" => ttot, "nsteps" => nsteps, "dt" => dt,
        "p_per_step" => p_per_step, "sigma_vpm" => sigma_vpm_overwrite,
        "sigma_vlm_surf" => sigma_vlm_surf,
        "defer_geometry_F2" => defer_geometry,
        "unsteady_shedcrit" => unsteady_shedcrit, "vlm_rlx" => vlm_rlx,
        "geom_relax" => geom_relax, "force_relax" => force_relax,
        "unsteady_force_model" => unsteady_force_model,
        "eta_force" => eta_force, "vlm_regularize" => vlm.VLMSolver.regularize,
        "vpm_relaxation" => vpm_relaxation_name,
        "fmm_relative_tolerance" => fmm_relative_tolerance,
        "fmm_absolute_tolerance" => fmm_absolute_tolerance,
        "viscous" => viscous_model, "core_spreading_beta" => core_spreading_beta,
        "wake_sphere_factor" => wake_sphere_factor, "plate" => validation_plate,
    ), 2)
end

uns.run_simulation(simulation, nsteps;
    Vinf=Vinf,
    rho=rho,
    p_per_step=Int(p_per_step),
    max_particles=Int(max_particles),
    sigma_vlm_solver=sigma_vlm_solver,
    sigma_vlm_surf=sigma_vlm_surf,
    sigma_rotor_surf=sigma_vlm_surf,
    sigma_vpm_overwrite=sigma_vpm_overwrite,
    vpm_fmm=vpm_fmm_settings,
    vpm_viscous = vpm_viscous, # New VPM Viscous scheme
    vpm_relaxation=vpm_relaxation_scheme,
    shed_starting=shed_starting,
    shed_unsteady=use_unsteady_shedding,
    shed_boundarylayer=shed_boundarylayer,
    boundarylayer_prescribedCd=boundarylayer_prescribed_cd,
    boundarylayer_d=boundarylayer_dipole_width,
    unsteady_shedcrit=unsteady_shedcrit,
    omit_shedding=omit_shedding_rows,
    wake_coupled=true,
    vlm_rlx=vlm_rlx,
    extra_runtime_function=runtime_pipeline,
    save_path=save_path,
    run_name=run_name,
    create_savepath=false,
    prompt=false,
    nsteps_save=max(nsteps_save, 1),
    save_horseshoes=true
)

# ---------------- SAVE VALIDATION CSV ----------------

using DelimitedFiles

disp_path = joinpath(save_path, "tip_displacement.csv")

open(disp_path, "w") do io
    println(io, "time,root_z,tip_z")
    writedlm(io, hcat(time_history, root_history, tip_history), ',')
end

println("Saved validation displacement history:")
println(disp_path)

diag_path = joinpath(save_path, run_name * "_coupling_diagnostics.csv")
open(diag_path, "w") do io
    println(io, "step,force_residual,geometry_residual")
    n = length(step_hist)
    for k in 1:n
        gres = k <= length(geom_res_hist) ? geom_res_hist[k] : NaN
        fres = k <= length(force_res_hist) ? force_res_hist[k] : NaN
        println(io, "$(step_hist[k]),$(fres),$(gres)")
    end
end

close(diag_io)
close(sock)
close(force_trace_io)
println("Fluid v9 finished.")
println("Outputs: $save_path")
println("Diagnostics: $diag_path")
println("Force trace: $force_trace_path")

# F26: time, thrust and Ct are pushed once per callback, so the lengths match.
ct_path = joinpath(save_path, "thrust_coefficient_history.csv")
open(ct_path, "w") do io
    println(io, "time,thrust,Ct")
    writedlm(io, hcat(time_history, thrust_history, Ct_history), ',')
end

println("Saved Ct history: $ct_path")

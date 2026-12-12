AOA = solver_cfg.aoa
magVinf = solver_cfg.vinf
rho = solver_cfg.rho
nu = solver_cfg.nu
DEBUG_IO = solver_cfg.debug_io

span = solver_cfg.span
root_chord = solver_cfg.root_chord
tip_chord = solver_cfg.tip_chord
leading_edge_sweep = solver_cfg.leading_edge_sweep
b = span
twist_root = solver_cfg.twist_root
twist_tip = solver_cfg.twist_tip
n_span = solver_cfg.n_span
eta_cp = solver_cfg.eta_cp
eta_bv = solver_cfg.eta_bv

ttot = solver_cfg.ttot
nsteps = solver_cfg.nsteps
dt = solver_cfg.dt
p_per_step = solver_cfg.p_per_step
lambda_vpm = solver_cfg.lambda_vpm
sigma_vpm_overwrite = lambda_vpm * magVinf * dt / max(p_per_step, 1)
sigma_vlm_solver = solver_cfg.sigma_vlm_solver
sigma_vlm_surf = solver_cfg.sigma_vlm_surface * b
shed_starting = wake_cfg.shed_starting
use_unsteady_shedding = wake_cfg.shed_unsteady
unsteady_shedcrit = wake_cfg.unsteady_shedcrit
vlm_rlx = solver_cfg.vlm_rlx

geom_relax = coupling_cfg.geom_relax
force_relax = coupling_cfg.force_relax
disp_scale_x = solver_cfg.disp_scale_x
disp_scale_y = solver_cfg.disp_scale_y
disp_scale_z = solver_cfg.disp_scale_z
wake_remove_every = wake_cfg.remove_every
wake_sphere_factor = wake_cfg.sphere_factor
wake_strength_min_factor = wake_cfg.wake_strength_min
wake_strength_max_factor = wake_cfg.wake_strength_max
wake_sigma_min_factor = wake_cfg.wake_sigma_min
wake_sigma_max_factor = wake_cfg.wake_sigma_max
wake_coupled = wake_cfg.wake_coupled

span_sampling_mode = coupling_cfg.span_sampling
solid_ny_for_sampling = coupling_cfg.solid_ny
custom_span_stride = coupling_cfg.custom_stride

Vinf = configured_freestream(
    magVinf, AOA, solver_cfg.freestream_gradient, solver_cfg.freestream_oscillation,
    solver_cfg.freestream_wavenumber, solver_cfg.freestream_frequency,
    solver_cfg.freestream_phase, solver_cfg.freestream_reference,
)
freestream_gradient = solver_cfg.freestream_gradient
freestream_amplitude = solver_cfg.freestream_oscillation
polar_label = isempty(solver_cfg.section_polar) ? "disabled" : solver_cfg.section_polar

if any(x -> !iszero(x), freestream_gradient)
    @warn "Spatial freestream gradient is active for VLM force evaluation; this FLOWVPM version advects wake particles using Uinf(t) sampled at the global origin, so wake convection does not resolve spatial gradients."
end
if any(x -> !iszero(x), freestream_amplitude)
    @warn "Synthetic spatial-temporal gust enabled. FLOWVPM advects wake particles with the gust sampled at the global origin; wake convection does not resolve spatial gust variation. This is a prescribed gust, not resolved turbulence/LES."
end

vlm.VLMSolver._regularize(solver_cfg.regularize_vlm)

# Wind axes of the reference freestream (audit F3): lift is normal and drag
# parallel to the mean freestream U[cos a, 0, sin a], not the body z/x axes.
drag_dir = [cosd(AOA), 0.0, sind(AOA)]
lift_dir = [-sind(AOA), 0.0, cosd(AOA)]

# FLOWVLM builds the reference geometry with its fixed constants pn (bound
# vortex) and pm (control point); any other config value would silently mix
# chord locations (audit F45).
abs(eta_cp - vlm.pm) <= 1e-12 || error("eta_cp=$(eta_cp) differs from FLOWVLM pm=$(vlm.pm)")
abs(eta_bv - vlm.pn) <= 1e-12 || error("eta_bv=$(eta_bv) differs from FLOWVLM pn=$(vlm.pn)")
# The Kutta-Joukowski panel force acts on the bound vortex (FLOWUnsteady
# applies it on segment AB only), so the structure must receive it there
# (audit F4). Older versions sent the control-point location 3/4 c.
eta_force = solver_cfg.eta_force
abs(eta_force - eta_bv) <= 1e-12 || error(
    "eta_force=$(eta_force): the Kutta-Joukowski force acts at the bound vortex eta_bv=$(eta_bv)")
unsteady_force_model = solver_cfg.unsteady_force_model

println(
    "Fluid config: AoA=$(AOA) deg, U=$(magVinf) m/s, rho=$(rho), nu=$(nu), span=$(span), " *
    "n_span=$(n_span), nsteps=$(nsteps), dt=$(dt), p_per_step=$(p_per_step), " *
    "polar=$(polar_label), vpm_sfs=$(solver_cfg.vpm_sfs), " *
    "shed_boundarylayer=$(solver_cfg.shed_boundarylayer)"
)

wing = make_cantilever_template(
    span, root_chord, tip_chord, leading_edge_sweep, 0.0, twist_root, twist_tip, n_span
)
wing_ref = deepcopy(wing)

# Optional coupled MMS (verification/mms_2). Inactive unless a manifest is
# given with --mms-manifest or VARFLEXI_MMS_MANIFEST; production runs are
# unchanged. The manifest carries the analytic target and the tabulated
# no-penetration source; see verification/mms_2/README.md.
mms_manifest_path = strip(string(something(args["mms_manifest"], get(ENV, "VARFLEXI_MMS_MANIFEST", ""))))
mms_enabled = !isempty(mms_manifest_path)
mms_rk3_stage_trace = NamedTuple[]
mms_rt = nothing
# Separate top-level statement so the included methods are visible (world age).
mms_enabled && include(joinpath(@__DIR__, "..", "..", "verification", "mms_2", "fluid_mms.jl"))
if mms_enabled
    isempty(solver_cfg.section_polar) || error("MMS: section_polar must be empty (no parasitic-drag model in the target)")
    lowercase(strip(solver_cfg.vpm_sfs)) in ("none", "off", "false") || error("MMS: vpm_sfs must be none")
    wake_cfg.viscous_scheme == "None" || error("MMS: viscous_scheme must be none (inviscid target)")
    p_per_step == 0 || error("MMS: particles_per_step must be 0 (the manufactured vorticity is seeded, not shed)")
    wake_cfg.wake_coupled || error("MMS: wake_coupled must be true (the BC source enters _extraVinf2)")
    mms_rt = FluidMMS2.load_runtime(mms_manifest_path)
    abs(mms_rt.dt - dt) <= 1e-12 * dt || error("MMS: manifest dt $(mms_rt.dt) differs from fluid dt $(dt)")
    mms_rt.nsteps == nsteps || error("MMS: manifest nsteps $(mms_rt.nsteps) differs from fluid nsteps $(nsteps)")
    vpm_integration = MMSRK3StateSource(FluidMMS2.particle_source, mms_rk3_stage_trace;
                                        initialize! = pf -> FluidMMS2.seed!(mms_rt, pf))
    # vlm_patch.jl always enables FLOWVLM's additive core_rad = 1e-9 m^2. That
    # fixed dimensional offset has no continuum limit (its relative effect on
    # Gamma grows ~ n_span^2), so the MMS verifies the unregularized operator,
    # which the continuum lifting-line model represents. Collinear self-terms
    # are still removed by FLOWVLM's collinearity test.
    vlm.VLMSolver._regularize(false)
    FluidMMS2.install_bc_source!(() -> wing)
    println("MMS active: manifest $(mms_manifest_path)")
else
    vpm_integration = vpm.rungekutta3
end

polar_path = isempty(solver_cfg.section_polar_path) ? nothing : solver_cfg.section_polar_path
parasitic_args = polar_path === nothing ? () : (read_path=polar_path,)
aerodynamic_force_calculator = uns.generate_calc_aerodynamicforce(
    add_parasiticdrag=!isempty(solver_cfg.section_polar),
    airfoilpolar=solver_cfg.section_polar,
    parasiticdrag_args=parasitic_args,
)

system = vlm.WingSystem()
vlm.addwing(system, "Wing", wing)
vlm.setVinf(system, Vinf)
ensure_gamma!(system, vlm.get_m(system))
previous_force_system = Ref(deepcopy(system))
vehicle = uns.VLMVehicle(system; vlm_system=system, wake_system=system)

Vvehicle(t) = zeros(3)
anglevehicle(t) = zeros(3)
maneuver = uns.KinematicManeuver((), (), Vvehicle, anglevehicle)

simulation = uns.Simulation(
    vehicle, maneuver, 0.0, 0.0, ttot;
    Vinit=zeros(3), Winit=zeros(3)
)

fluid_dir = normpath(joinpath(@__DIR__, ".."))
final_dir = normpath(joinpath(fluid_dir, ".."))
save_path = isabspath(solver_cfg.save_path) ?
            solver_cfg.save_path :
            normpath(joinpath(final_dir, solver_cfg.save_path))
run_name = solver_cfg.run_name
create_savepath = solver_cfg.create_savepath
prompt = solver_cfg.prompt
nsteps_save = solver_cfg.nsteps_save
save_horseshoes = solver_cfg.save_horseshoes
# FLOWUnsteady's create_savepath does `rm -rf save_path` inside run_simulation,
# which used to delete everything written below (run metadata, config
# snapshots, geometry CSV, the open force-trace JSONL) (audit F39). Prepare the
# directory here instead and pass create_savepath=false to run_simulation.
if create_savepath
    vpm.create_path(save_path, prompt)
else
    mkpath(save_path)
end

estimated_particles = Int(ceil((nsteps + 1) * (vlm.get_m(vehicle.vlm_system) * (p_per_step + 1) + p_per_step)))
max_particles = max(
    solver_cfg.max_particles,
    Int(ceil(solver_cfg.max_particles_safety_factor * estimated_particles))
)
omit_shedding_rows = Int[]

# Inner fixed-point Gamma iteration (inner_gamma.jl). Off (0 sweeps) keeps
# vlm_rlx a Float64 and FLOWUnsteady's own solve.
inner_gamma = nothing
if inner_gamma_cfg.sweeps > 0 && !mms_enabled
    wake_cfg.wake_coupled || error("inner_gamma_iterations > 0 requires wake_coupled: true")
    use_unsteady_shedding || error("inner_gamma_iterations > 0 requires unsteady: true")
    inner_gamma = InnerGammaIteration(
        inner_gamma_cfg.sweeps, inner_gamma_cfg.tol, inner_gamma_cfg.omega0,
        inner_gamma_cfg.omega_min, inner_gamma_cfg.omega_max, inner_gamma_cfg.aitken,
        vlm_rlx, wake_cfg.wake_coupled, unsteady_shedcrit, shed_starting,
        1.0, sigma_vpm_overwrite, omit_shedding_rows, NTuple{5,Float64}[])
    println("Inner Gamma iteration: $(inner_gamma_cfg.sweeps) sweeps, tol $(inner_gamma_cfg.tol), " *
            "omega0 $(inner_gamma_cfg.omega0), Aitken $(inner_gamma_cfg.aitken), outer relaxation $(vlm_rlx)")
end
vlm_rlx_arg = inner_gamma === nothing ? vlm_rlx : inner_gamma

rmv_strength = 2 * 2 / max(p_per_step, 1) * dt / (1 / 12)
minmaxGamma = rmv_strength .* [wake_strength_min_factor, wake_strength_max_factor]
if wake_cfg.wake_strength_max_abs > 0
    # Problem-scaled cap (strength_max_abs); the lower bound keeps the example scaling.
    minmaxGamma = [minmaxGamma[1], wake_cfg.wake_strength_max_abs]
end
wake_treatment_strength = uns.remove_particles_strength(
    minmaxGamma[1]^2, minmaxGamma[2]^2; every_nsteps=max(wake_remove_every, 1)
)

minmaxsigma = sigma_vpm_overwrite .* [wake_sigma_min_factor, wake_sigma_max_factor]
wake_treatment_sigma = uns.remove_particles_sigma(
    minmaxsigma[1], minmaxsigma[2]; every_nsteps=max(wake_remove_every, 1)
)

wake_treatment_sphere = uns.remove_particles_sphere(
    (wake_sphere_factor * b)^2, 1; Xoff=[0.5 * b, 0.0, 0.0]
)

if mms_enabled
    # The MMS population is the seeded manufactured vorticity; pruning would
    # delete it. FLOWUnsteady monitors must return a Bool (false = continue).
    wake_treatment = (args...; kwargs...) -> false
else
    wake_treatment = uns.concatenate(
        wake_treatment_sphere,
        wake_treatment_strength,
        wake_treatment_sigma
    )
end

vpm_fmm_settings = vpm.FMM(
    p=wake_cfg.fmm_p,
    ncrit=wake_cfg.fmm_ncrit,
    theta=wake_cfg.fmm_theta,
    shrink_recenter=wake_cfg.fmm_shrink_recenter,
    relative_tolerance=wake_cfg.fmm_relative_tolerance,
    absolute_tolerance=wake_cfg.fmm_absolute_tolerance,
    autotune_p=wake_cfg.fmm_autotune_p,
    autotune_ncrit=wake_cfg.fmm_autotune_ncrit,
    autotune_reg_error=wake_cfg.fmm_autotune_regularization,
    default_rho_over_sigma=wake_cfg.fmm_default_rho_over_sigma,
    min_ncrit=wake_cfg.fmm_minimum_ncrit
)

core_spreading_beta = wake_cfg.core_spreading_beta   # FluidConfig.core_spreading_beta_from
vpm_viscous = wake_cfg.viscous_scheme == "CoreSpreading" ?
              vpm.CoreSpreading(nu, sigma_vpm_overwrite, production_zeta_fmm_compat!;
                                beta=core_spreading_beta,
                                itmax=wake_cfg.core_spreading_itmax,
                                iterror=wake_cfg.core_spreading_iterror,
                                verbose=!wake_cfg.core_spreading_iterror) :
              vpm.Inviscid()
vpm_sfs = configured_vpm_sfs(solver_cfg.vpm_sfs)

# Preserve exact configs and effective solver settings for each execution.
run_id = replace(string(round(Int, time() * 1.0e6)), "." => "")
run_metadata_dir = joinpath(save_path, "_run_metadata", "$(run_name)_$(run_id)")
mkpath(run_metadata_dir)
config_snapshots = Dict{String, Any}()
for (label, source) in (("fluid", args["fluid"]), ("solid", args["solid"]), ("coupling", args["coupling"]))
    source_path = abspath(source)
    isfile(source_path) || error("Cannot snapshot missing $(label) config: $(source_path)")
    snapshot_path = joinpath(run_metadata_dir, "$(label)_params.yaml")
    cp(source_path, snapshot_path; force=false)
    config_snapshots[label] = Dict(
        "path" => relpath(snapshot_path, save_path),
        "sha256" => bytes2hex(sha256(read(source_path))),
    )
end
run_metadata = Dict{String, Any}(
    "schema_version" => 1,
    "run_id" => run_id,
    "created_utc" => string(Dates.now(Dates.UTC)),
    "created_unix" => time(),
    "run_name" => run_name,
    "config_snapshots" => config_snapshots,
    "effective" => Dict(
        "dt" => dt, "nsteps" => nsteps, "rho" => rho, "nu" => nu,
        "vinf" => magVinf, "aoa_deg" => AOA, "span" => span,
        "root_chord" => root_chord, "tip_chord" => tip_chord,
        "leading_edge_sweep" => leading_edge_sweep, "twist_root" => twist_root,
        "twist_tip" => twist_tip, "n_span" => n_span, "p_per_step" => p_per_step,
        "lambda_vpm" => lambda_vpm, "sigma_vpm_overwrite" => sigma_vpm_overwrite,
        "max_particles" => max_particles,
        "dynamic_particle_prefix" => run_name * "_pfield",
        "static_particle_prefix" => run_name * "_staticpfield",
        "viscous_scheme" => wake_cfg.viscous_scheme,
        "core_spreading_beta" => core_spreading_beta,
        "core_spreading_itmax" => wake_cfg.core_spreading_itmax,
        "core_spreading_iterror" => wake_cfg.core_spreading_iterror,
        "vpm_sfs" => solver_cfg.vpm_sfs,
        "vlm_relaxation" => vlm_rlx,
        "inner_gamma_iteration" => inner_gamma === nothing ? Dict("enabled" => false) : Dict(
            "enabled" => true, "max_sweeps" => inner_gamma.max_sweeps, "tolerance" => inner_gamma.tol,
            "omega0" => inner_gamma.omega0, "omega_bounds" => [inner_gamma.omega_min, inner_gamma.omega_max],
            "aitken" => inner_gamma.aitken),
        "vlm_kernel_regularization" => solver_cfg.regularize_vlm,
        "unsteady_shedcrit" => unsteady_shedcrit,
        "unsteady_force_model" => solver_cfg.unsteady_force_model,
        "force_application_eta_chord" => solver_cfg.eta_force,
        "vpm_relaxation" => mms_enabled ? "none" : solver_cfg.vpm_relaxation,
        "structural_velocity_in_bc" => true,
        "lift_direction" => [-sind(AOA), 0.0, cosd(AOA)],
        "drag_direction" => [cosd(AOA), 0.0, sind(AOA)],
        "mms" => mms_enabled ? Dict(
            "manifest" => mms_manifest_path, "shedding" => false, "particle_pruning" => false,
            "vpm_UJ" => "UJ_direct", "vpm_relaxation" => "none", "vlm_kernel_regularization" => false,
        ) : Dict("enabled" => false),
        "fmm" => Dict(
            "p" => wake_cfg.fmm_p, "ncrit" => wake_cfg.fmm_ncrit,
            "theta" => wake_cfg.fmm_theta,
            "shrink_recenter" => wake_cfg.fmm_shrink_recenter,
            "relative_tolerance" => wake_cfg.fmm_relative_tolerance,
            "absolute_tolerance" => wake_cfg.fmm_absolute_tolerance,
            "autotune_p" => wake_cfg.fmm_autotune_p,
            "autotune_ncrit" => wake_cfg.fmm_autotune_ncrit,
            "autotune_regularization" => wake_cfg.fmm_autotune_regularization,
            "default_rho_over_sigma" => wake_cfg.fmm_default_rho_over_sigma,
            "minimum_ncrit" => wake_cfg.fmm_minimum_ncrit,
        ),
        "freestream" => Dict(
            "gradient" => solver_cfg.freestream_gradient,
            "oscillation" => solver_cfg.freestream_oscillation,
            "wavenumber" => solver_cfg.freestream_wavenumber,
            "frequency_hz" => solver_cfg.freestream_frequency,
            "phase_rad" => solver_cfg.freestream_phase,
            "reference" => solver_cfg.freestream_reference,
        ),
    ),
)
open(joinpath(run_metadata_dir, "run_metadata.json"), "w") do io
    JSON.print(io, run_metadata, 2)
    println(io)
end
println("Run provenance: $(joinpath(run_metadata_dir, "run_metadata.json"))")

println(
    "Shedding config: spanwise-only wing, n_span=$(n_span), " *
    "wake_sphere_factor=$(wake_sphere_factor), wake_remove_every=$(wake_remove_every), " *
    "wake_strength_factors=($(wake_strength_min_factor),$(wake_strength_max_factor)), " *
    "wake_strength_range=($(minmaxGamma[1]),$(minmaxGamma[2])), " *
    "wake_sigma_factors=($(wake_sigma_min_factor),$(wake_sigma_max_factor)), " *
    "estimated_particles=$(estimated_particles), max_particles=$(max_particles)"
)

sock = connect_to_server(coupling_cfg.host, coupling_cfg.port)

m_span = vlm.get_m(wing)
ys_ref = [wing_ref._ym[i] for i in 1:m_span]
eta_span_fluid = [clamp(ys_ref[i] / span, 0.0, 1.0) for i in 1:m_span]
eta_span_coupling = build_coupling_eta_span(
    m_span, solid_ny_for_sampling, span_sampling_mode; custom_stride=custom_span_stride
)
if span_sampling_mode in ("midpoint", "custom-stride")
    assert_eta_close("Fluid VLM eta vs coupling eta", eta_span_fluid, eta_span_coupling; mode=span_sampling_mode)
end
eta_span_force_payload = span_sampling_mode == "custom-stride" ? eta_span_coupling : eta_span_fluid
eta_chord_force = [eta_force]
# Reference node span positions (m+1) for the station -> node interpolation (F13).
yn_ref = [Float64(wing_ref._ywingdcr[i]) for i in 1:m_span+1]
issorted(ys_ref) && issorted(yn_ref) || error("VLM stations/nodes must be ordered root -> tip")

u_prev_cp = zeros(Float64, m_span, 3)
u_prev_le = zeros(Float64, m_span, 3)
u_prev_te = zeros(Float64, m_span, 3)
omega_prev_cp = zeros(Float64, m_span, 3)
forces_prev = zeros(Float64, m_span, 3)    # previous raw force, for the increment metric only

if solver_cfg.save_geometry_csv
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
end

if DEBUG_IO
    println("Coordinate system check: x=chord, y=span, z=normal")
    println("FLUID first CP/LE/TE = ", [wing_ref._xm[1], wing_ref._ym[1], wing_ref._zm[1]], " / ",
            [wing_ref._xlwingdcr[1], wing_ref._ywingdcr[1], wing_ref._zlwingdcr[1]], " / ",
            [wing_ref._xtwingdcr[1], wing_ref._ywingdcr[1], wing_ref._ztwingdcr[1]])
end

step_hist = Int[]
force_res_hist = Float64[]
force_ref_norm_hist = Float64[]
force_rel_error_hist = Float64[]
geom_res_hist = Float64[]
geom_ref_norm_hist = Float64[]
geom_rel_error_hist = Float64[]
lift_hist = Float64[]
drag_hist = Float64[]
cl_hist = Float64[]
cd_hist = Float64[]
cm_hist = Float64[]
fluid_time_hist = Float64[]
fluid_step_time_hist = Float64[]
fluid_interstep_time_hist = Float64[]
previous_callback_end_ns = Ref{UInt64}(0)
force_trace_path = joinpath(save_path, run_name * "_force_payload_history.jsonl")
force_trace_io = open(force_trace_path, "w")
force_payload_history = Dict{String,Any}[]
wake_probe_history = Dict{String,Any}[]
diag_path = joinpath(save_path, run_name * "_coupling_diagnostics.csv")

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
              "Set fluid n_span or coupling communication span consistently.")
    end
end
if haskey(msg0, "eta_span") && length(msg0["eta_span"]) == m_span
    eta_span_solid = Float64.(msg0["eta_span"])
    assert_eta_close("Solid eta_span vs coupling eta", eta_span_solid, eta_span_coupling; mode=span_sampling_mode)
end
apply_from_message!(msg0; first_step=true, step=0)
# Later geometries are applied after FLOWUnsteady's previous-state snapshot (F2).
register_kinematic_hook!(vehicle, apply_pending_geometry!)

step_ref = Ref(0)
runtime_pipeline = uns.concatenate(wake_treatment, coupling_runtime_function)

function parse_scalar(raw::AbstractString)
    value = strip(split(raw, "#"; limit=2)[1])
    isempty(value) && return ""
    if value in ("null", "~")
        return nothing
    elseif lowercase(value) in ("true", "false")
        return lowercase(value) == "true"
    elseif startswith(value, "\"") && endswith(value, "\"")
        return value[2:end-1]
    elseif startswith(value, "'") && endswith(value, "'")
        return value[2:end-1]
    elseif startswith(value, "[") && endswith(value, "]")
        body = strip(value[2:end-1])
        isempty(body) && return Any[]
        return [parse_scalar(part) for part in split(body, ",")]
    end

    try
        return parse(Int, value)
    catch
    end
    try
        return parse(Float64, value)
    catch
    end
    return value
end

# Flat YAML subset shared by config/*.yaml and the sweep scripts (audit F5):
#   key: scalar | key: [a, b, ...] | key:\n- a\n- b   (block list)
# Anything else (indented/nested mappings, flow mappings, unparseable lines,
# duplicate keys) is an error instead of being silently skipped: PyYAML keeps
# the last duplicate, so a duplicate would make the Python solid/coupler and
# the Julia fluid read different values.
function load_simple_yaml(path::AbstractString)
    isfile(path) || error("Config file not found: $(path)")
    out = Dict{String, Any}()
    list_key = nothing
    bare_keys = String[]
    for (lineno, line) in enumerate(eachline(path))
        stripped = strip(line)
        (isempty(stripped) || startswith(stripped, "#")) && continue
        where = "$(path):$(lineno)"
        if startswith(stripped, "- ") || stripped == "-"
            list_key === nothing && error("$where: list item without a preceding `key:` line")
            push!(out[list_key], parse_scalar(strip(stripped[2:end])))
            continue
        end
        (startswith(line, " ") || startswith(line, "\t")) &&
            error("$where: indented line (nested mappings are not supported): $(stripped)")
        startswith(stripped, "{") && error("$where: top-level flow mapping is not supported")
        parts = split(line, ":"; limit=2)
        length(parts) == 2 || error("$where: cannot parse `$(stripped)`")
        key = String(strip(parts[1]))
        isempty(key) && error("$where: empty key")
        haskey(out, key) && error("$where: duplicate key '$(key)'")
        raw = strip(split(parts[2], "#"; limit=2)[1])
        startswith(raw, "{") && error("$where: nested mapping under '$(key)' is not supported")
        if isempty(raw)
            out[key] = Any[]
            list_key = key
            push!(bare_keys, key)
        else
            out[key] = parse_scalar(parts[2])
            list_key = nothing
        end
    end
    # A bare `key:` with no list items is YAML null.
    for k in bare_keys
        isempty(out[k]) && (out[k] = nothing)
    end
    return out
end

function cfg_get(cfg::Dict{String, Any}, key::String, default; duplicate::Symbol=:last)
    if !haskey(cfg, key) || cfg[key] === nothing
        return default
    end
    value = cfg[key]
    if value isa Vector && !(value isa AbstractString)
        return duplicate == :first ? first(value) : last(value)
    end
    return value
end

as_float(cfg, key, default; duplicate::Symbol=:last) = Float64(cfg_get(cfg, key, default; duplicate=duplicate))
as_int(cfg, key, default; duplicate::Symbol=:last) = Int(cfg_get(cfg, key, default; duplicate=duplicate))
as_bool(cfg, key, default; duplicate::Symbol=:last) = Bool(cfg_get(cfg, key, default; duplicate=duplicate))
as_string(cfg, key, default; duplicate::Symbol=:last) = String(cfg_get(cfg, key, default; duplicate=duplicate))

function choose_viscous_scheme(raw)
    value = lowercase(strip(String(raw)))
    if startswith(value, "corespreading")
        return "CoreSpreading"
    elseif value in ("none", "nothing", "false", "off")
        return "None"
    end
    @warn "Unknown viscous_scheme=$(raw); defaulting to CoreSpreading"
    return "CoreSpreading"
end

# CoreSpreading beta: the flat key `core_spreading_beta` (used by the Heathcote
# validation, beta = 1.5 as in the former validation driver); without the key the
# previous behaviour is kept (VARFLEXI_CORE_SPREADING_BETA, default 1.0). A key
# that disagrees with the environment variable is an error, not a silent choice.
function core_spreading_beta_from(fluid)
    env_raw = strip(get(ENV, "VARFLEXI_CORE_SPREADING_BETA", ""))
    env_beta = isempty(env_raw) ? nothing : parse(Float64, env_raw)
    key_beta = cfg_get(fluid, "core_spreading_beta", nothing)
    beta = key_beta === nothing ? something(env_beta, 1.0) : Float64(key_beta)
    if key_beta !== nothing && env_beta !== nothing && env_beta != beta
        error("core_spreading_beta=$(beta) in the fluid config disagrees with VARFLEXI_CORE_SPREADING_BETA=$(env_beta)")
    end
    isfinite(beta) && beta > 0 || error("core_spreading_beta must be finite and positive, got $(beta)")
    return beta
end

function load_configs(fluid_path::AbstractString, solid_path::AbstractString, coupling_path::AbstractString)
    fluid = load_simple_yaml(fluid_path)
    solid = load_simple_yaml(solid_path)
    coupling = load_simple_yaml(coupling_path)

    ttot = as_float(coupling, "total_time", as_float(fluid, "total_time", 5.0))
    nsteps = as_int(coupling, "n_steps", as_int(fluid, "nsteps", 1000))
    dt = ttot / nsteps

    vinf = as_float(fluid, "vinf", 8.0)
    p_per_step = as_int(fluid, "particles_per_step", 1.0)
    lambda_vpm = as_float(fluid, "lambda_vpm", 2.0)
    span = as_float(solid, "span", as_float(fluid, "span", 0.8))

    solver_cfg = SolverConfig(
        as_string(fluid, "run_name", "fluid"),
        as_float(fluid, "aoa_deg", 8.0),
        vinf,
        as_float(fluid, "rho", 1.0),
        as_float(fluid, "nu", 1.0e-6),
        ttot,
        nsteps,
        dt,
        p_per_step,
        lambda_vpm,
        as_float(fluid, "relaxation", 0.7),
        as_float(fluid, "sigma_solver", -1.0),
        as_float(fluid, "sigma_surface", 0.05),
        as_int(fluid, "n_span", as_int(coupling, "communication_span", 80)),
        as_int(fluid, "n_chord", 1),
        as_float(fluid, "eta_cp", 0.75),
        as_float(fluid, "eta_bv", 0.25),
        span,
        as_float(solid, "root_chord", as_float(fluid, "root_chord", 0.12)),
        as_float(solid, "tip_chord", as_float(fluid, "tip_chord", 0.12)),
        as_float(solid, "leading_edge_sweep", as_float(fluid, "leading_edge_sweep", 0.0)),
        as_float(fluid, "twist_root", 0.0),
        as_float(fluid, "twist_tip", 0.0),
        as_float(fluid, "dihedral", 0.0),
        as_float(fluid, "x", 1.0),
        as_float(fluid, "y", 1.0),
        as_float(fluid, "z", 1.0),
        as_string(fluid, "save_directory", "results/fluid"),
        as_bool(fluid, "create_savepath", as_bool(fluid, "create_directory", true)),
        as_bool(fluid, "prompt", false),
        as_int(fluid, "nsteps_save", as_int(fluid, "save_every", 1)),
        as_bool(fluid, "save_horseshoes", true),
        as_bool(fluid, "save_geometry_csv", true),
        lowercase(get(ENV, "COUPLING_DEBUG_IO", "0")) ∉ ("0", "false", "no"),
        as_bool(fluid, "regularize_vlm", false),
        as_int(fluid, "max_particles", 400000),
        as_float(fluid, "max_particles_safety_factor", 3.0),
        as_string(fluid, "section_polar", ""),
        as_string(fluid, "section_polar_path", ""),
        Float64.(get(fluid, "freestream_gradient", zeros(9))),
        Float64.(get(fluid, "freestream_oscillation", zeros(3))),
        Float64.(get(fluid, "freestream_wavenumber", zeros(3))),
        as_float(fluid, "freestream_frequency_hz", 0.0),
        deg2rad(as_float(fluid, "freestream_phase_deg", 0.0)),
        Float64.(get(fluid, "freestream_reference", zeros(3))),
        as_bool(fluid, "shed_boundarylayer", false),
        as_float(fluid, "boundarylayer_prescribed_cd", 0.1),
        as_float(fluid, "boundarylayer_dipole_width", 0.0),
        as_string(fluid, "vpm_sfs", "none"),
        lowercase(strip(as_string(fluid, "unsteady_force_model", "none"))),
        as_float(fluid, "eta_force", as_float(fluid, "eta_bv", 0.25)),
        lowercase(strip(as_string(fluid, "vpm_relaxation", "correctedpedrizzetti"))),
    )

    # The lifting line has one chordwise panel and no dihedral handling; these
    # keys used to be read and ignored (audit F74).
    solver_cfg.n_chord == 1 || error("n_chord=$(solver_cfg.n_chord): only one chordwise panel is supported")
    iszero(solver_cfg.dihedral) || error("dihedral=$(solver_cfg.dihedral): dihedral is not implemented")
    solver_cfg.unsteady_force_model in ("none", "bernoulli", "flowunsteady_legacy") || error(
        "unsteady_force_model must be none | bernoulli | flowunsteady_legacy, got $(solver_cfg.unsteady_force_model)")
    solver_cfg.vpm_relaxation in ("none", "pedrizzetti", "correctedpedrizzetti") || error(
        "vpm_relaxation must be none | pedrizzetti | correctedpedrizzetti, got $(solver_cfg.vpm_relaxation)")

    solver_cfg.shed_boundarylayer && solver_cfg.boundarylayer_dipole_width <= 0.0 &&
        error("shed_boundarylayer requires boundarylayer_dipole_width > 0")

    wake_cfg = WakeConfig(
        as_int(fluid, "remove_every", 100),
        as_float(fluid, "sphere_factor", 200.0),
        as_float(fluid, "strength_min_factor", as_float(fluid, "min_factor", 1.0e-8; duplicate=:first)),
        as_float(fluid, "strength_max_factor", as_float(fluid, "max_factor", 50.0; duplicate=:first)),
        as_float(fluid, "sigma_min_factor", as_float(fluid, "min_factor", 1.0e-3; duplicate=:last)),
        as_float(fluid, "sigma_max_factor", as_float(fluid, "max_factor", 50.0; duplicate=:last)),
        as_bool(fluid, "start_with_wake", true),
        as_bool(fluid, "unsteady", true),
        as_float(fluid, "unsteady_criterion", 1.0e-10),
        as_bool(fluid, "wake_coupled", true),
        as_int(fluid, "p", 4),
        as_int(fluid, "ncrit", 50),
        as_float(fluid, "theta", 0.4),
        as_bool(fluid, "shrink_recenter", true),
        as_float(fluid, "relative_tolerance", 1.0e-3),
        as_float(fluid, "absolute_tolerance", 1.0e-3),
        as_bool(fluid, "autotune_p", true),
        as_bool(fluid, "autotune_ncrit", true),
        as_bool(fluid, "autotune_regularization", false),
        as_float(fluid, "default_rho_over_sigma", 1.0),
        as_int(fluid, "minimum_ncrit", 3),
        choose_viscous_scheme(cfg_get(fluid, "viscous_scheme", "CoreSpreading")),
        core_spreading_beta_from(fluid),
        as_float(fluid, "strength_max_abs", 0.0),
        as_int(fluid, "core_spreading_itmax", 15),
        as_bool(fluid, "core_spreading_iterror", true),
    )
    wake_cfg.wake_strength_max_abs >= 0 || error("strength_max_abs must be >= 0 (0 = off)")
    wake_cfg.core_spreading_itmax >= 1 || error("core_spreading_itmax must be >= 1")

    # FLOWUnsteady's VLM2VPM sheds TRAILING vorticity when the criterion is <= 0
    # and spanwise (unsteady, Kelvin) vorticity only when it is > 0. It calls the
    # shedding twice per step (before the solve with -1, after it with this
    # value), so 0 sheds the trailing wake twice and never sheds dGamma
    # (audit N1). Use a tiny positive value; 0.01 (FLOWUnsteady's default)
    # silently drops increments below 1 % of Gamma per step.
    if wake_cfg.shed_unsteady && !(wake_cfg.unsteady_shedcrit > 0)
        error("unsteady_criterion=$(wake_cfg.unsteady_shedcrit) with unsteady=true: must be > 0 " *
              "(<= 0 re-sheds the trailing wake and never sheds the unsteady wake). Use e.g. 1e-10.")
    end

    custom_stride = cfg_get(coupling, "custom_span_stride", nothing)
    coupling_cfg = CouplingConfig(
        as_string(coupling, "host", "127.0.0.1"),
        as_int(coupling, "port", 9000),
        solver_cfg.n_span,
        as_int(solid, "ny", 240),
        lowercase(strip(as_string(coupling, "span_sampling_mode", "node-stride"))),
        custom_stride === nothing ? nothing : Int(custom_stride),
        as_float(coupling, "geom_relax", 1.0),
        as_float(coupling, "force_relax", 1.0),
    )

    return solver_cfg, wake_cfg, coupling_cfg
end

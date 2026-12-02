# Opt-in diagnostic of the wake near the lifting surface (off by default; it only
# adds output). For each station: distance from the nearest non-static particle to
# the control point and to the bound-vortex midpoint, in units of that particle's
# core size, with the particle's |Gamma| and sigma.
const WAKE_PROXIMITY_DIAG = lowercase(strip(get(ENV, "VARFLEXI_WAKE_PROXIMITY_DIAG", "0"))) in ("1", "true", "yes")

function wake_proximity(pfield, cps, bvs)
    n = vpm.get_np(pfield)
    m = length(cps)
    out = Dict{String,Any}("cp_d_over_sigma" => fill(Inf, m), "cp_d_m" => fill(Inf, m),
        "cp_gamma" => zeros(m), "cp_sigma" => zeros(m), "cp_x" => [zeros(3) for _ in 1:m],
        "bv_d_over_sigma" => fill(Inf, m), "bv_gamma" => zeros(m))
    for k in 1:n
        P = vpm.get_particle(pfield, k)
        vpm.get_static(P)[] > 0 && continue
        X = vpm.get_X(P); sg = vpm.get_sigma(P)[]; G = norm(vpm.get_Gamma(P))
        for i in 1:m
            d = norm(X .- cps[i])
            if d / sg < out["cp_d_over_sigma"][i]
                out["cp_d_over_sigma"][i] = d / sg; out["cp_d_m"][i] = d
                out["cp_gamma"][i] = G; out["cp_sigma"][i] = sg; out["cp_x"][i] = Float64.(collect(X))
            end
            db = norm(X .- bvs[i]) / sg
            if db < out["bv_d_over_sigma"][i]
                out["bv_d_over_sigma"][i] = db; out["bv_gamma"][i] = G
            end
        end
    end
    for key in ("cp_d_over_sigma", "cp_d_m", "bv_d_over_sigma")
        out[key] = [isfinite(v) ? v : -1.0 for v in out[key]]
    end
    return out
end

function coupling_runtime_function(sim, PFIELD, T, DT; vprintln=(s)->nothing)
    step_start_ns = time_ns()
    step_ref[] += 1
    step = step_ref[]
    fluid_interstep_time = previous_callback_end_ns[] == 0 ? NaN :
        (step_start_ns - previous_callback_end_ns[]) / 1.0e9

    # MMS initial data (verification/mms_2): seed the manufactured vorticity,
    # re-solve the t=0 circulation with the same wake-coupled operator and BC
    # source used at every later step (FLOWUnsteady's first solve uses a
    # semi-infinite wake and no extraVinf), and start the two-level dGamma/dt
    # of the unsteady force from Gamma_h(0) - dt*dGamma*/dt(0), so the first
    # rate is consistent instead of dividing the spatial error by dt.
    if mms_enabled && step == 1
        FluidMMS2.seed!(mms_rt, PFIELD)
        gamma0 = FluidMMS2.initial_solve!(mms_rt, system, wing, PFIELD, Vinf, Float64(T))
        ensure_gamma!(previous_force_system[], m_span)
        previous_force_system[].sol["Gamma"] = [
            gamma0[i] - Float64(DT) * FluidMMS2.gamma(mms_rt.target, Float64(wing_ref._ym[i]), Float64(T); kt=1)
            for i in 1:m_span
        ]
    end

    if step == 1 && !mms_enabled
        # No earlier state exists at the first callback. Start the two-level
        # dGamma/dt and FLOWUnsteady's discrete surface velocity Vtran from the
        # current state (dGamma/dt = 0, Vtran = 0) instead of from the
        # Gamma = 0 template, which produced a start impulse of ~5x the steady
        # load when the unsteady term was included (audit F11).
        ensure_gamma!(system, m_span)
        previous_force_system[] = deepcopy(system)
        previous_force_system[].sol["Gamma"] = copy(system.sol["Gamma"])
    end

    ensure_gamma!(wing, m_span)
    gamma_w = wing.sol["Gamma"]
    for i in 1:m_span
        isfinite(gamma_w[i]) || error("Non-finite bound circulation at span element $i, step $step")
    end

    # Geometry used by this step's solve. The structural geometry received at
    # the end of this callback is applied later by the kinematic hook (F2).
    # Edge/bound-vortex values are panel (span-midpoint) averages of the node
    # arrays, i.e. the same stations as the coupling payload (F13).
    A_h = uns._get_Xs(system, "A"; t=T)
    B_h = uns._get_Xs(system, "B"; t=T)
    nodes_le = [[Float64(wing._xlwingdcr[k]), Float64(wing._ywingdcr[k]), Float64(wing._zlwingdcr[k])] for k in 1:m_span+1]
    nodes_te = [[Float64(wing._xtwingdcr[k]), Float64(wing._ywingdcr[k]), Float64(wing._ztwingdcr[k])] for k in 1:m_span+1]
    geometry_cp_absolute = [
        [Float64(wing._xm[i]), Float64(wing._ym[i]), Float64(wing._zm[i])]
        for i in 1:m_span
    ]
    geometry_le_absolute = [0.5 .* (nodes_le[i] .+ nodes_le[i+1]) for i in 1:m_span]
    geometry_te_absolute = [0.5 .* (nodes_te[i] .+ nodes_te[i+1]) for i in 1:m_span]
    # Kutta-Joukowski force point: midpoint of the bound vortex AB (1/4 chord).
    geometry_bv_absolute = [Float64.(0.5 .* (A_h[i] .+ B_h[i])) for i in 1:m_span]
    # Non-circulatory/unsteady part acts at mid-chord (centroid of the panel area).
    geometry_mid_absolute = [0.5 .* (geometry_le_absolute[i] .+ geometry_te_absolute[i]) for i in 1:m_span]

    ensure_gamma!(system, m_span)
    ensure_gamma!(previous_force_system[], m_span)
    populate_vpm_force_velocity_fields!(system, PFIELD, DT, T)
    frow_kj = aerodynamic_force_calculator(
        system, previous_force_system[], PFIELD, Vinf, DT, rho; t=T
    )
    # FLOWUnsteady stores -rho dGamma/dt * area as "Funs-vector" and leaves it
    # out of the total by default. Its sign is opposite to unsteady Bernoulli
    # (rho (U gamma + d/dt int gamma)) and with one chordwise panel it is ~2.5x
    # the flat-plate added mass (audit F10), so it is only added on request.
    s_uns = unsteady_force_model == "none" ? 0.0 :
            unsteady_force_model == "bernoulli" ? -1.0 : 1.0
    f_uns_raw = get(system.sol, "Funs-vector", nothing)
    if s_uns != 0.0
        f_uns_raw === nothing && error("unsteady_force_model=$(unsteady_force_model) but FLOWUnsteady did not compute Funs-vector")
        length(f_uns_raw) == m_span || error("FLOWUnsteady Funs-vector size mismatch")
    end
    force_kj = Vector{Vector{Float64}}(undef, m_span)
    force_uns = Vector{Vector{Float64}}(undef, m_span)
    length(frow_kj) == m_span || error("FLOWUnsteady force count mismatch: received $(length(frow_kj)), expected $m_span")
    for i in 1:m_span
        fk = Float64.(frow_kj[i])
        (length(fk) == 3 && all(isfinite, fk)) || error("Non-finite FLOWUnsteady force at span element $i")
        fu = s_uns == 0.0 ? zeros(3) : s_uns .* Float64.(f_uns_raw[i])
        all(isfinite, fu) || error("Non-finite unsteady force at span element $i")
        force_kj[i] = fk
        force_uns[i] = fu
    end
    frow = [force_kj[i] .+ force_uns[i] for i in 1:m_span]
    # Retain this time level before the next received geometry is applied;
    # FLOWUnsteady uses it for both dGamma/dt and its discrete surface velocity.
    previous_force_system[] = deepcopy(system)
    previous_force_system[].sol["Gamma"] = copy(system.sol["Gamma"])

    # Forces are sent unrelaxed: under-relaxation, if any, is applied once, in
    # the coupler (audit F43; it used to be applied in fluid, coupler and solid).
    prev_snapshot = copy(forces_prev)
    force_out = [copy(frow[i]) for i in 1:m_span]
    for i in 1:m_span
        forces_prev[i, :] .= force_out[i]
    end
    np = vpm.get_np(PFIELD)
    if step == 1 || step % 20 == 0 || step == nsteps
        println("Fluid step $step/$nsteps: Particles=$np, sample force=$(force_out[1])")
    end

    force_mat = reduce(vcat, (reshape(force_out[k], 1, 3) for k in 1:length(force_out)))
    # Step-to-step change of the panel forces (a time increment, not a solver
    # residual: the coupling is a single pass per step) (audit F40).
    force_inc = step == 1 ? NaN : norm(force_mat - prev_snapshot)
    force_ref_norm = norm(force_mat)
    force_rel_inc = step == 1 ? NaN : force_inc / max(force_ref_norm, 1.0e-300)
    push!(step_hist, step)
    push!(fluid_time_hist, Float64(T))
    push!(force_res_hist, force_inc)
    push!(force_ref_norm_hist, force_ref_norm)
    push!(force_rel_error_hist, force_rel_inc)

    # Wind-axis lift/drag (F3); body-axis normal/axial forces kept separately.
    lift = sum(dot(force_out[i], lift_dir) for i in 1:m_span)
    drag = sum(dot(force_out[i], drag_dir) for i in 1:m_span)
    normal_force = sum(force_mat[:, 3])
    axial_force = -sum(force_mat[:, 1])
    ref_area = max(span * root_chord, 1.0e-16)
    q_inf = 0.5 * rho * sum(
        sum(abs2, Vinf([wing._xm[i], wing._ym[i], wing._zm[i]], T)) for i in 1:m_span
    ) / m_span
    denom = max(q_inf * ref_area, 1.0e-16)
    cl = lift / denom
    cd = drag / denom
    # Pitching moment (nose-up positive about +y) about the root quarter chord.
    # Each force part acts where it is physically applied: the Kutta-Joukowski
    # force on the bound vortex (1/4 c), the unsteady part at mid-chord (F4).
    # Section moments are about the section leading edge.
    x_moment_reference = minimum(wing_ref._xlwingdcr) + 0.25 * root_chord
    z_moment_reference = minimum(wing_ref._zlwingdcr)
    my_about(p, ref_x, ref_z, f) = (p[3] - ref_z) * f[1] - (p[1] - ref_x) * f[3]
    moment_y = 0.0
    station_cm = zeros(Float64, m_span)
    station_cl = zeros(Float64, m_span)
    station_cd = zeros(Float64, m_span)
    station_my = zeros(Float64, m_span)
    for i in 1:m_span
        le = geometry_le_absolute[i]
        te = geometry_te_absolute[i]
        chord_i = max(norm(te - le), 1.0e-16)
        dy_i = abs(Float64(wing._ywingdcr[i+1] - wing._ywingdcr[i]))
        panel_area = max(chord_i * dy_i, 1.0e-16)
        fk, fu = force_kj[i], force_uns[i]
        pk, pu = geometry_bv_absolute[i], geometry_mid_absolute[i]
        my_section = my_about(pk, le[1], le[3], fk) + my_about(pu, le[1], le[3], fu)
        moment_y += my_about(pk, x_moment_reference, z_moment_reference, fk) +
                    my_about(pu, x_moment_reference, z_moment_reference, fu)
        station_my[i] = my_section
        station_cl[i] = dot(force_out[i], lift_dir) / max(q_inf * panel_area, 1.0e-16)
        station_cd[i] = dot(force_out[i], drag_dir) / max(q_inf * panel_area, 1.0e-16)
        station_cm[i] = my_section / max(q_inf * panel_area * chord_i, 1.0e-16)
    end
    cm = moment_y / max(q_inf * ref_area * root_chord, 1.0e-16)
    fluid_step_time = (time_ns() - step_start_ns) / 1.0e9
    rk3_source_stages = mms_enabled && length(mms_rk3_stage_trace) >= 3 ?
                        last(mms_rk3_stage_trace, 3) : NamedTuple[]
    rk3_stage_times = Float64[row.time for row in rk3_source_stages]
    rk3_stage_source_norms = [
        Dict(
            "position_l2_norm" => row.position_source_l2_norm,
            "circulation_l2_norm" => row.circulation_source_l2_norm,
            "core_l2_norm" => row.core_source_l2_norm,
        ) for row in rk3_source_stages
    ]
    push!(lift_hist, lift)
    push!(drag_hist, drag)
    push!(cl_hist, cl)
    push!(cd_hist, cd)
    push!(cm_hist, cm)
    push!(fluid_step_time_hist, fluid_step_time)
    push!(fluid_interstep_time_hist, fluid_interstep_time)

    if step == 1 || step == nsteps || step % max(nsteps_save, 1) == 0
        probe_x = minimum(wing_ref._xlwingdcr) .+ root_chord .* [1.1, 1.5, 2.0]
        probes = [Float64[probe_x[i], 0.5span, 0.0] for i in eachindex(probe_x)]
        vind = uns.Vvpm_on_Xs(PFIELD, probes; dt=DT)
        rec = Dict{String,Any}("step"=>step, "time_s"=>Float64(T), "particle_count"=>np)
        for i in eachindex(probes)
            vtot = Float64.(Vinf(probes[i], T)) .+ Float64.(vind[i])
            rec["probe_$(i)_x_m"] = probes[i][1]
            rec["probe_$(i)_vx_m_s"] = vtot[1]
            rec["probe_$(i)_vy_m_s"] = vtot[2]
            rec["probe_$(i)_vz_m_s"] = vtot[3]
            rec["probe_$(i)_speed_m_s"] = norm(vtot)
        end
        push!(wake_probe_history, rec)
    end

    if mms_enabled
        FluidMMS2.record!(mms_rt, step, Float64(T), PFIELD, system, wing, frow,
                          copy(system.sol["Gamma"]), sigma_vlm_surf, Vinf)
    end

    trace_record = Dict(
            "step" => step,
            "fluid_time_s" => Float64(T),
            "dt" => Float64(DT),
            "n_span" => m_span,
            "n_chord" => 1,
            "indexing" => "span-major",
            "bound_circulation" => Float64.(gamma_w),
            # Surface velocity seen by the no-penetration condition in this
            # solve, Vkin = -(X^n - X^(n-1))/dt at the control points (F2).
            "kinematic_velocity_cp" => haskey(system.sol, "Vkin") ?
                [Float64.(v) for v in system.sol["Vkin"]] : nothing,
            # Opt-in diagnostic (VARFLEXI_WAKE_PROXIMITY_DIAG=1): nearest free
            # particle to each control point and bound-vortex midpoint.
            "wake_proximity" => WAKE_PROXIMITY_DIAG ?
                wake_proximity(PFIELD, geometry_cp_absolute, geometry_bv_absolute) : nothing,
            "particle_count" => np,
            "rVPM_RK3_stage_times_s" => rk3_stage_times,
            "rVPM_RK3_stage_source_norms" => rk3_stage_source_norms,
            "force" => force_out,
            "force_kutta_joukowski" => force_kj,
            "force_unsteady" => force_uns,
            "unsteady_force_model" => unsteady_force_model,
            "force_application_point_absolute" => geometry_bv_absolute,
            "unsteady_force_point_absolute" => geometry_mid_absolute,
            "geometry_cp_absolute" => geometry_cp_absolute,
            "geometry_le_absolute" => geometry_le_absolute,
            "geometry_te_absolute" => geometry_te_absolute,
            "station_cl" => station_cl,
            "station_cd" => station_cd,
            "station_cm" => station_cm,
            "station_moment_y_Nm" => station_my,
            "particles" => np,
            "lift" => lift,
            "drag" => drag,
            "normal_force" => normal_force,
            "axial_force" => axial_force,
            "lift_direction" => lift_dir,
            "drag_direction" => drag_dir,
            "cl" => cl,
            "cd" => cd,
            "cm" => cm,
            "q_inf" => q_inf,
            "ref_area" => ref_area,
            "force_increment" => isfinite(force_inc) ? force_inc : nothing,
            "force_reference_norm" => force_ref_norm,
            "force_relative_increment" => isfinite(force_rel_inc) ? force_rel_inc : nothing,
            "fluid_step_time" => fluid_step_time,
            "fluid_interstep_time" => isfinite(fluid_interstep_time) ? fluid_interstep_time : nothing,
            "fluid_advance_between_callbacks_time" => isfinite(fluid_interstep_time) ? fluid_interstep_time : nothing,
        )
    push!(force_payload_history, trace_record)
    # Stream the trace (it used to be held in memory and written at the end).
    println(force_trace_io, JSON.json(trace_record))
    flush(force_trace_io)

    socket_record = Dict(
        "step" => step,
        "fluid_time_s" => Float64(T),
        "n_span" => m_span,
        "n_chord" => 1,
        "indexing" => "span-major",
        "bound_circulation" => Float64.(gamma_w),
        "particle_count" => np,
        "rVPM_RK3_stage_times_s" => rk3_stage_times,
        "rVPM_RK3_stage_source_norms" => rk3_stage_source_norms,
        "dt" => dt,
        "ttot" => ttot,
        "eta_span" => eta_span_force_payload,
        "eta_chord" => eta_chord_force,
        "force" => force_out,
        "force_kutta_joukowski" => force_kj,
        "force_unsteady" => force_uns,
        "eta_chord_unsteady" => [0.5],
        "unsteady_force_model" => unsteady_force_model,
        "force_application_point_absolute" => geometry_bv_absolute,
        "unsteady_force_point_absolute" => geometry_mid_absolute,
        "station_cl" => station_cl,
        "station_cd" => station_cd,
        "station_cm" => station_cm,
        "station_moment_y_Nm" => station_my,
        "geometry_cp_absolute" => geometry_cp_absolute,
        "geometry_le_absolute" => geometry_le_absolute,
        "geometry_te_absolute" => geometry_te_absolute,
        "lift" => lift,
        "drag" => drag,
        "normal_force" => normal_force,
        "axial_force" => axial_force,
        "lift_direction" => lift_dir,
        "drag_direction" => drag_dir,
        "cl" => cl,
        "cd" => cd,
        "cm" => cm,
        "q_inf" => q_inf,
        "ref_area" => ref_area,
        "force_increment" => isfinite(force_inc) ? force_inc : nothing,
        "force_reference_norm" => force_ref_norm,
        "force_relative_increment" => isfinite(force_rel_inc) ? force_rel_inc : nothing,
        "fluid_step_time" => fluid_step_time,
        "fluid_interstep_time" => isfinite(fluid_interstep_time) ? fluid_interstep_time : nothing,
        "fluid_advance_between_callbacks_time" => isfinite(fluid_interstep_time) ? fluid_interstep_time : nothing,
    )
    write(sock, JSON.json(socket_record) * "\n")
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
        # Stored now, applied by the kinematic hook after FLOWUnsteady's
        # previous-geometry snapshot at the start of the next step (F2).
        apply_from_message!(msg; first_step=false, step=step, defer=true)
        geom_res = norm(u_prev_cp - u_prev_snapshot)
        geom_ref_norm = norm(u_prev_cp)
        geom_rel_error = geom_res / max(geom_ref_norm, 1.0e-300)
        push!(geom_res_hist, geom_res)
        push!(geom_ref_norm_hist, geom_ref_norm)
        push!(geom_rel_error_hist, geom_rel_error)
    end

    previous_callback_end_ns[] = time_ns()
    return step >= nsteps
end

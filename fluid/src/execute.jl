include(joinpath(@__DIR__, "visualization_metadata.jl"))

# rVPM relaxation. FLOWVPM's plain `pedrizzetti` rotates Gamma_p towards the
# local vorticity and shrinks |Gamma_p| by sqrt(1 - 2r(1-r)(1 - cos theta)) at
# every application (its own docstring: "made the strength to continually
# decrease over time") - numerical dissipation of the wake. The corrected form
# keeps the particle strength magnitude (damping inventory S5).
vpm_relaxation_scheme = mms_enabled ? vpm.relaxation_none :
    solver_cfg.vpm_relaxation == "none" ? vpm.relaxation_none :
    solver_cfg.vpm_relaxation == "pedrizzetti" ? vpm.pedrizzetti : vpm.correctedpedrizzetti

uns.run_simulation(simulation, nsteps;
    Vinf=Vinf,
    rho=rho,
    mu=rho * nu,
    p_per_step=Int(p_per_step),
    max_particles=Int(max_particles),
    sigma_vlm_solver=sigma_vlm_solver,
    sigma_vlm_surf=sigma_vlm_surf,
    sigma_rotor_surf=sigma_vlm_surf,
    sigma_vpm_overwrite=sigma_vpm_overwrite,
    vpm_fmm=vpm_fmm_settings,
    vpm_viscous = vpm_viscous,
    vpm_formulation=vpm.rVPM,
    vpm_kernel=vpm.gaussianerf,
    vpm_UJ=mms_enabled ? vpm.UJ_direct : vpm.UJ_fmm,
    vpm_SFS=vpm_sfs,
    vpm_integration=vpm_integration,
    vpm_transposed=true,
    vpm_relaxation=vpm_relaxation_scheme,
    vpm_surface=true,
    shed_starting=mms_enabled ? false : shed_starting,
    shed_unsteady=mms_enabled ? false : use_unsteady_shedding,
    shed_boundarylayer=mms_enabled ? false : solver_cfg.shed_boundarylayer,
    boundarylayer_prescribedCd=solver_cfg.boundarylayer_prescribed_cd,
    boundarylayer_d=solver_cfg.boundarylayer_dipole_width,
    unsteady_shedcrit=unsteady_shedcrit,
    omit_shedding=omit_shedding_rows,
    wake_coupled=wake_coupled,
    vlm_rlx=vlm_rlx_arg,
    extra_runtime_function=runtime_pipeline,
    save_path=save_path,
    run_name=run_name,
    create_savepath=false,   # prepared in setup.jl (F39)
    prompt=prompt,
    nsteps_save=nsteps_save,
    save_horseshoes=save_horseshoes
)

write_visualization_time_metadata(save_path, run_name, Float64(dt))

if mms_enabled
    FluidMMS2.finish!(mms_rt)
    mms_stage_path = joinpath(save_path, run_name * "_mms_rk3_stage_history.csv")
    open(mms_stage_path, "w") do io
        println(io, "stage,time_s,particle_count,position_source_l2_norm_m_per_s,circulation_source_l2_norm_strength_per_s,core_source_l2_norm_m_per_s")
        for row in mms_rk3_stage_trace
            println(io, "$(row.stage),$(row.time),$(row.particle_count),$(row.position_source_l2_norm),$(row.circulation_source_l2_norm),$(row.core_source_l2_norm)")
        end
    end
    println("MMS RK3 stage history: $mms_stage_path")
end

# The force trace was streamed by the callback (setup.jl no longer lets
# FLOWUnsteady delete the output directory after it was opened).
close(force_trace_io)

    open(diag_path, "w") do io
    println(
        io,
        "step,fluid_time_s,force_increment,force_reference_norm,force_relative_increment," *
        "geometry_increment,geometry_reference_norm,geometry_relative_increment," *
        "lift,drag,cl,cd,cm,fluid_step_time,fluid_advance_between_callbacks_time"
    )
    n = length(step_hist)
    for k in 1:n
        gres = k <= length(geom_res_hist) ? geom_res_hist[k] : NaN
        gref = k <= length(geom_ref_norm_hist) ? geom_ref_norm_hist[k] : NaN
        grel = k <= length(geom_rel_error_hist) ? geom_rel_error_hist[k] : NaN
        fres = k <= length(force_res_hist) ? force_res_hist[k] : NaN
        fref = k <= length(force_ref_norm_hist) ? force_ref_norm_hist[k] : NaN
        frel = k <= length(force_rel_error_hist) ? force_rel_error_hist[k] : NaN
        lift = k <= length(lift_hist) ? lift_hist[k] : NaN
        drag = k <= length(drag_hist) ? drag_hist[k] : NaN
        cl = k <= length(cl_hist) ? cl_hist[k] : NaN
        cd = k <= length(cd_hist) ? cd_hist[k] : NaN
        cm = k <= length(cm_hist) ? cm_hist[k] : NaN
        step_time = k <= length(fluid_step_time_hist) ? fluid_step_time_hist[k] : NaN
        interstep_time = k <= length(fluid_interstep_time_hist) ? fluid_interstep_time_hist[k] : NaN
        # Callback k runs at T = (k-1) dt (FLOWUnsteady calls it after setting
        # T = pfield.t); the old label step*dt was one step late (audit F12).
        time_value = fluid_time_hist[k]
        println(io, "$(step_hist[k]),$(time_value),$(fres),$(fref),$(frel),$(gres),$(gref),$(grel),$(lift),$(drag),$(cl),$(cd),$(cm),$(step_time),$(interstep_time)")
    end
end

if inner_gamma !== nothing
    inner_gamma_path = write_inner_gamma_history(
        joinpath(save_path, run_name * "_inner_gamma_history.csv"), inner_gamma, dt)
    println("Inner Gamma iteration history: $inner_gamma_path")
end

station_path = joinpath(save_path, run_name * "_aerodynamic_station_history.csv")
open(station_path, "w") do io
    println(io, "step,time_s,station,x_cp_m,y_cp_m,z_cp_m,bound_circulation_m2_s,fx_N,fy_N,fz_N,lift_N,drag_N,moment_y_Nm,cl_section,cd_section,cm_section,section_chord_pitch_deg,structural_aoa_deg")
    # lift/drag in wind axes of the reference freestream (F3)
    for rec in force_payload_history
        forces = rec["force"]
        points = rec["geometry_cp_absolute"]
        # Coupled payloads now carry all three geometry station sets.  The
        # fallback keeps post-processing compatible with histories produced
        # before edge geometry was recorded.
        leading_edges = get(rec, "geometry_le_absolute", points)
        trailing_edges = get(rec, "geometry_te_absolute", points)
        gamma = rec["bound_circulation"]
        my = rec["station_moment_y_Nm"]
        cls, cds, cms = rec["station_cl"], rec["station_cd"], rec["station_cm"]
        for i in eachindex(forces)
            f, p = forces[i], points[i]
            le, te = leading_edges[i], trailing_edges[i]
            # Structural chord pitch in the x-z plane, and its AoA contribution
            # for a reference freestream along +x. Angles are degrees.
            pitch_deg = rad2deg(atan(te[3] - le[3], te[1] - le[1]))
            aoa_deg = -pitch_deg
            vals = (rec["step"], rec["fluid_time_s"], i, p[1], p[2], p[3], gamma[i],
                    f[1], f[2], f[3], dot(f, lift_dir), dot(f, drag_dir), my[i], cls[i], cds[i], cms[i], pitch_deg, aoa_deg)
            println(io, join(vals, ","))
        end
    end
end

probe_path = joinpath(save_path, run_name * "_wake_probe_history.csv")
if !isempty(wake_probe_history)
    probe_columns = sort!(collect(keys(first(wake_probe_history))))
    open(probe_path, "w") do io
        println(io, join(probe_columns, ","))
        for row in wake_probe_history
            println(io, join((get(row, key, NaN) for key in probe_columns), ","))
        end
    end
end

function disconnect_server(sock)

    close(sock)

    println("Fluid socket closed.")

end


disconnect_server(sock)
println("Fluid v9 finished.")
println("Outputs: $save_path")
println("Diagnostics: $diag_path")
println("Aerodynamic station history: $station_path")
!isempty(wake_probe_history) && println("Wake probe history: $probe_path")
println("Force trace: $force_trace_path")

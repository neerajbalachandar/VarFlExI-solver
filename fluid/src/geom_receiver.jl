"""
    apply_from_message!(msg; first_step=false, step=0, defer=!first_step)

Decode the structural geometry message and move the VLM wing.

The solid sends LE/TE displacements at the coupling stations (panel span
midpoints). They are interpolated to the m+1 VLM nodes (F13), the bound vortex
is placed at eta_bv and the control point at eta_cp along the chord.

With `defer=true` (every step after the initial one) the geometry is stored and
applied by the kinematic hook right after FLOWUnsteady snapshots the previous
geometry, so the next solve sees the structural velocity (F2, see
kinematic_hook.jl). The initial geometry is applied immediately.
"""
function apply_from_message!(msg; first_step::Bool=false, step::Int=0, defer::Bool=!first_step)
    u_le, u_te, u_cp, u_bv, used_edge_payload = extract_le_te_cp_bv(msg, eta_span_fluid)
    omega_le, omega_te, omega_cp, omega_bv = extract_rotations(msg, eta_span_fluid)
    # Rotational (drilling) payloads are always zero in this coupling; applying
    # them used node/panel-mixed lever arms, so refuse non-zero values instead.
    for om in (omega_le, omega_te)
        maximum(abs, om; init=0.0) == 0.0 || error("Non-zero rotation payload is not supported")
    end

    # User-controlled scaling for debug/consistency sweeps.
    for u in (u_cp, u_le, u_te, u_bv)
        u[:, 1] .*= disp_scale_x
        u[:, 2] .*= disp_scale_y
        u[:, 3] .*= disp_scale_z
    end

    if used_edge_payload
        u_le .= geom_relax .* u_le .+ (1 - geom_relax) .* u_prev_le
        u_te .= geom_relax .* u_te .+ (1 - geom_relax) .* u_prev_te
    else
        u_cp .= geom_relax .* u_cp .+ (1 - geom_relax) .* u_prev_cp
        u_le .= u_cp
        u_te .= u_cp
    end

    # Station (panel-midpoint) control points from the edges; node arrays for
    # the bound vortex and the LE/TE nodes (F13).
    u_cp .= (1 - eta_cp) .* u_le .+ eta_cp .* u_te
    u_le_n = stations_to_nodes(u_le, ys_ref, yn_ref)
    u_te_n = stations_to_nodes(u_te, ys_ref, yn_ref)
    u_bv_n = (1 - eta_bv) .* u_le_n .+ eta_bv .* u_te_n

    u_prev_cp .= u_cp
    u_prev_le .= u_le
    u_prev_te .= u_te
    omega_prev_cp .= omega_cp

    if defer
        pending_geometry[] = (copy(u_cp), u_bv_n, u_le_n, u_te_n)
    else
        update_geometry_absolute_spanwise!(wing, wing_ref, u_cp, u_bv_n, u_le_n, u_te_n)
        ensure_gamma!(wing, m_span)
    end

    if DEBUG_IO && (first_step || step == 1 || step % 20 == 0)
        println("RECV geometry mode = ", used_edge_payload ? "LE/TE direct" : "legacy geometry->sampled",
                defer ? " (deferred to kinematic hook)" : "")
        println("RECV first CP/LE/TE = ", vec(u_cp[1, :]), " / ", vec(u_le[1, :]), " / ", vec(u_te[1, :]))
        println("RECV last  CP/LE/TE = ", vec(u_cp[end, :]), " / ", vec(u_le[end, :]), " / ", vec(u_te[end, :]))
    end
end

const pending_geometry = Ref{Any}(nothing)

"""Apply the geometry stored by the last callback (called from the kinematic hook)."""
function apply_pending_geometry!()
    p = pending_geometry[]
    p === nothing && return nothing
    pending_geometry[] = nothing
    update_geometry_absolute_spanwise!(wing, wing_ref, p...)
    ensure_gamma!(wing, m_span)
    return nothing
end

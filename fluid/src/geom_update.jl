"""
    stations_to_nodes(u_st, y_st, y_nodes)

Interpolate station (panel-midpoint) displacements `u_st` (m x 3, at span
positions `y_st`) to the m+1 VLM node positions `y_nodes`: linear between
neighbouring stations, linear extrapolation beyond the first/last station.
Second-order accurate for a smooth field (audit F13: previously node i simply
took the value of panel min(i, m), a half-panel shift that put the bound vortex
and the edges at w(y + dy/2) while the control point had w(y), i.e. a spurious
twist w' dy / c, and never moved the root node with the structure).
"""
function stations_to_nodes(u_st::AbstractMatrix, y_st::AbstractVector, y_nodes::AbstractVector)
    m = size(u_st, 1)
    @assert length(y_st) == m
    out = zeros(Float64, length(y_nodes), size(u_st, 2))
    if m == 1
        out .= reshape(u_st[1, :], 1, :)
        return out
    end
    for (k, y) in enumerate(y_nodes)
        j = searchsortedlast(y_st, y)          # y_st[j] <= y < y_st[j+1]
        j = clamp(j, 1, m - 1)                 # extrapolate with the end intervals
        w = (y - y_st[j]) / (y_st[j+1] - y_st[j])
        out[k, :] .= (1 - w) .* u_st[j, :] .+ w .* u_st[j+1, :]
    end
    return out
end

"""
    update_geometry_absolute_spanwise!(wing, wing_ref, u_cp, u_vortex_nodes, u_le_nodes, u_te_nodes)

Move the FLOWVLM wing: control points (m) by `u_cp`; bound-vortex nodes
(`_xn/_yn/_zn`, m+1) and LE/TE nodes (`*wingdcr`, m+1) by the node
displacements. All node arrays are (m+1) x 3 and refer to the reference node
positions of `wing_ref`.
"""
function update_geometry_absolute_spanwise!(wing, wing_ref, u_cp, u_vortex, u_le, u_te)
    m = vlm.get_m(wing)
    @assert size(u_cp) == (m, 3)
    @assert size(u_vortex) == (m + 1, 3)
    @assert size(u_le) == (m + 1, 3)
    @assert size(u_te) == (m + 1, 3)
    @assert length(wing._xlwingdcr) == m + 1

    for i in 1:m
        wing._xm[i] = wing_ref._xm[i] + u_cp[i, 1]
        wing._ym[i] = wing_ref._ym[i] + u_cp[i, 2]
        wing._zm[i] = wing_ref._zm[i] + u_cp[i, 3]
    end

    for i in 1:(m + 1)
        wing._xn[i] = wing_ref._xn[i] + u_vortex[i, 1]
        wing._yn[i] = wing_ref._yn[i] + u_vortex[i, 2]
        wing._zn[i] = wing_ref._zn[i] + u_vortex[i, 3]
        wing._xlwingdcr[i] = wing_ref._xlwingdcr[i] + u_le[i, 1]
        wing._zlwingdcr[i] = wing_ref._zlwingdcr[i] + u_le[i, 3]
        wing._xtwingdcr[i] = wing_ref._xtwingdcr[i] + u_te[i, 1]
        wing._ztwingdcr[i] = wing_ref._ztwingdcr[i] + u_te[i, 3]
        # FLOWVLM stores one span coordinate per LE/TE node pair.
        wing._ywingdcr[i] = wing_ref._ywingdcr[i] + 0.5 * (u_le[i, 2] + u_te[i, 2])
    end

    wing._HSs = nothing
end

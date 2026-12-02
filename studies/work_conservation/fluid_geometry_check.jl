# Applies one structural LE/TE station displacement through the PRODUCTION
# fluid geometry code (fluid/src/{payload_decoder,interpolation,geom_update,
# geom_receiver,wing_geom}.jl on a FLOWVLM wing) and writes the resulting
# bound-vortex force-application points (midpoints of the horseshoe segment AB
# returned by FLOWVLM), LE/TE nodes and control points.
#
#   julia --project=<FLOWUnsteady env> fluid_geometry_check.jl in.json out.json
#
# in.json: span, root_chord, n_span, eta_cp, eta_bv, eta_span, u_le, u_te (n x 3).
# operator_verification.py compares out.json with its Python replica of G.
using JSON
using LinearAlgebra
import FLOWVLM as vlm

const SRC = joinpath(@__DIR__, "..", "..", "fluid", "src")
include(joinpath(SRC, "math_utils.jl"))
include(joinpath(SRC, "interpolation.jl"))
include(joinpath(SRC, "payload_decoder.jl"))
include(joinpath(SRC, "geom_update.jl"))
include(joinpath(SRC, "wing_geom.jl"))

inp = JSON.parsefile(ARGS[1])
span = Float64(inp["span"]); root_chord = Float64(inp["root_chord"])
n_span = Int(inp["n_span"])
# Globals read by geom_receiver.jl (same names as fluid/src/setup.jl).
eta_cp = Float64(inp["eta_cp"]); eta_bv = Float64(inp["eta_bv"])
abs(eta_cp - vlm.pm) <= 1e-12 || error("eta_cp differs from FLOWVLM pm")
abs(eta_bv - vlm.pn) <= 1e-12 || error("eta_bv differs from FLOWVLM pn")
disp_scale_x = 1.0; disp_scale_y = 1.0; disp_scale_z = 1.0
geom_relax = 1.0
DEBUG_IO = false
wing = make_cantilever_template(span, root_chord, root_chord, 0.0, 0.0, 0.0, 0.0, n_span)
wing_ref = deepcopy(wing)
m_span = vlm.get_m(wing)
ys_ref = [wing_ref._ym[i] for i in 1:m_span]
yn_ref = [Float64(wing_ref._ywingdcr[i]) for i in 1:m_span+1]
eta_span_fluid = [clamp(ys_ref[i] / span, 0.0, 1.0) for i in 1:m_span]
u_prev_cp = zeros(m_span, 3); u_prev_le = zeros(m_span, 3); u_prev_te = zeros(m_span, 3)
omega_prev_cp = zeros(m_span, 3)
include(joinpath(SRC, "geom_receiver.jl"))

function force_points(w)
    vlm.setVinf(w, (X, t) -> [1.0, 0.0, 0.0])
    w._HSs = nothing
    out = Vector{Vector{Float64}}()
    for i in 1:vlm.get_m(w)
        hs = vlm.getHorseshoe(w, i)
        push!(out, 0.5 .* (Float64.(hs[2]) .+ Float64.(hs[3])))
    end
    return out
end

ref_points = force_points(wing_ref)
msg = Dict{String,Any}(
    "n_span" => n_span, "n_chord" => 1, "indexing" => "span-major",
    "eta_span" => Float64.(inp["eta_span"]), "eta_chord" => [eta_cp],
    "geometry_le" => inp["u_le"], "geometry_te" => inp["u_te"],
    "rotation_le" => [zeros(3) for _ in 1:n_span], "rotation_te" => [zeros(3) for _ in 1:n_span],
)
apply_from_message!(msg; first_step=true, step=0)
def_points = force_points(wing)

out = Dict(
    "eta_span_fluid" => eta_span_fluid,
    "ys_ref" => ys_ref, "yn_ref" => yn_ref,
    "force_points_ref" => ref_points, "force_points_deformed" => def_points,
    "le_nodes" => [[wing._xlwingdcr[k], wing._ywingdcr[k], wing._zlwingdcr[k]] for k in 1:m_span+1],
    "te_nodes" => [[wing._xtwingdcr[k], wing._ywingdcr[k], wing._ztwingdcr[k]] for k in 1:m_span+1],
    "cp" => [[wing._xm[i], wing._ym[i], wing._zm[i]] for i in 1:m_span],
)
open(ARGS[2], "w") do io
    JSON.print(io, out)
end
println("fluid_geometry_check: wrote ", ARGS[2])

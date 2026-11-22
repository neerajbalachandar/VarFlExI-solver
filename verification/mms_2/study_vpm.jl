# Free-space rVPM field MMS (verification/mms_2): runs every requested case in
# one Julia process.  Production FLOWVPM pieces: rVPM formulation, transposed
# stretching, Gaussian-erf kernel, the low-storage RK3 recurrence (via the
# repository's stage-source adapter MMSRK3StateSource), FLOWUnsteady's
# Vvpm_on_Xs and FLOWVPM's zeta_direct for the Eulerian reconstruction.
#
# usage: julia --project=<FLOWUnsteady> study_vpm.jl request.json result.json

import FLOWVPM as vpm
import FLOWUnsteady as uns
using JSON
using LinearAlgebra

include(joinpath(@__DIR__, "..", "..", "fluid", "src", "mms_rk3.jl"))
include(joinpath(@__DIR__, "fluid_mms.jl"))
using .FluidMMS2

function run_case(T, c)
    h = Float64(c["h"]); lam = Float64(c["lambda"]); dt = Float64(c["dt"]); nsteps = Int(c["nsteps"])
    rt = FluidMMS2.standalone_runtime(T, h, lam, dt, nsteps)
    trace = NamedTuple[]
    integ = MMSRK3StateSource(FluidMMS2.particle_source, trace)
    npts = length(FluidMMS2.lattice_points(rt))
    pfield = vpm.ParticleField(npts + length(c["grid"]) + 10; formulation=vpm.rVPM, viscous=vpm.Inviscid(),
                               kernel=vpm.gaussianerf, UJ=vpm.UJ_direct, Uinf=t -> T.uinf,
                               relaxation=vpm.relaxation_none, integration=integ, transposed=true,
                               SFS=vpm.SFS_none)
    FluidMMS2.seed!(rt, pfield)
    t0 = time()
    for k in 1:nsteps
        vpm.nextstep(pfield, dt; relax=false)
    end
    wall = time() - t0
    pts = [Float64.(p) for p in c["grid"]]
    u, om = FluidMMS2.probe_fields(rt, pfield, pts)
    sig = [vpm.get_sigma(vpm.get_particle(pfield, i))[] for i in 1:vpm.get_np(pfield)]
    return Dict("label" => c["label"], "time" => Float64(pfield.t), "particles" => vpm.get_np(pfield),
                "u" => u, "omega" => om, "wall_s" => wall, "sigma_min" => minimum(sig), "sigma_max" => maximum(sig))
end

req = FluidMMS2.todict(JSON.parsefile(ARGS[1]))
T = FluidMMS2.Target(req["target"])
results = Any[]
for c in req["cases"]
    r = run_case(T, c)
    println("case $(r["label"]): particles=$(r["particles"]) t=$(r["time"]) wall=$(round(r["wall_s"], digits=1))s")
    push!(results, r)
end
open(ARGS[2], "w") do io
    JSON.print(io, Dict("results" => results))
end

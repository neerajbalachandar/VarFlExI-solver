# using Pkg

# Pkg.activate(joinpath(@__DIR__,"..", "..", ".."))
# Pkg.instantiate()

using Sockets
using JSON
using LinearAlgebra
using SHA
using Dates

import FLOWUnsteady as uns
import FLOWVLM as vlm
import FLOWVPM as vpm


include("src/FluidTypes.jl")
include("src/FluidConfig.jl")
include("src/cli.jl")

include("src/vlm_patch.jl")
include("src/math_utils.jl")
include("src/freestream.jl")
include("src/vpm_config.jl")
include("src/force_utils.jl")
include("src/interpolation.jl")
include("src/eta_mapping.jl")
include("src/socket.jl")
include("src/payload_decoder.jl")
include("src/geom_update.jl")
include("src/geom_receiver.jl")
include("src/kinematic_hook.jl")
include("src/wing_geom.jl")
include("src/runtime_callback.jl")
include("src/mms_rk3.jl")
include("src/inner_gamma.jl")

args = parse_cli()

solver_cfg, wake_cfg, coupling_cfg = load_configs(
    args["fluid"],
    args["solid"],
    args["coupling"],
)

inner_gamma_cfg = load_inner_gamma_config(args["fluid"])

include("src/setup.jl")
include("src/execute.jl")

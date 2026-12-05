"""
Julia side of the coupled VarFlExI MMS (verification/mms_2).

Analytic manufactured fields mirror `target.py` exactly (cross-checked by
`run_mms.py selftest`). The production fluid driver includes this file only
when it is started with `--mms-manifest`; nothing here is active otherwise.

Responsibilities
* seed the rVPM particles from the manufactured vorticity at t = 0;
* the full-state rVPM source (circulation and core size) at every RK3 stage;
* the manufactured no-penetration source r* injected into the production
  wake-coupled VLM solve through FLOWUnsteady's `_extraVinf2`;
* Eulerian (fixed-grid) reconstruction of the particle velocity/vorticity with
  FLOWVPM's own Biot-Savart kernel, and per-step interface diagnostics.
"""
module FluidMMS2

import FLOWVPM as vpm
import FLOWUnsteady as uns
import FLOWVLM as vlm
using LinearAlgebra
using JSON

const FOUR_PI = 4pi

# ------------------------------------------------------------------ target
struct Target
    span::Float64
    chord::Float64
    pn::Float64
    eta_cp::Float64
    uinf::Vector{Float64}
    sigma_surface::Float64
    st::Dict{String,Any}
    circ::Dict{String,Any}
    ring::Dict{String,Any}
    ring_c0::Vector{Float64}
    ring_uc::Vector{Float64}
    qy::Vector{Float64}   # static-field quadrature nodes in y
    qw::Vector{Float64}   # and weights
    include_wing::Bool    # false: free-space VPM study (no static wing particles)
end

function gauss_legendre(n)
    beta = [k / sqrt(4k^2 - 1) for k in 1:n-1]
    E = eigen(SymTridiagonal(zeros(n), beta))
    return E.values, 2 .* E.vectors[1, :] .^ 2
end

function composite_gauss(a, b, nsub, npts)
    xg, wg = gauss_legendre(npts)
    edges = range(a, b; length=nsub + 1)
    y = Float64[]; w = Float64[]
    for k in 1:nsub
        lo, hi = edges[k], edges[k+1]
        append!(y, 0.5 * (hi - lo) .* xg .+ 0.5 * (hi + lo))
        append!(w, 0.5 * (hi - lo) .* wg)
    end
    return y, w
end

todict(x::AbstractDict) = Dict{String,Any}(String(k) => todict(v) for (k, v) in x)
todict(x::AbstractVector) = Any[todict(v) for v in x]
todict(x) = x

function Target(m0::AbstractDict)
    m = todict(m0)
    qy, qw = composite_gauss(0.0, Float64(m["span"]), 48, 6)
    ring = m["ring"]
    Target(Float64(m["span"]), Float64(m["chord"]), Float64(m["pn"]), Float64(m["eta_cp"]),
           Float64.(m["uinf"]), Float64(m["sigma_surface"]), m["structure"], m["circulation"],
           ring, Float64.(ring["center0"]), Float64.(ring["center_velocity"]), qy, qw,
           Bool(get(m, "include_wing", true)))
end

function S(T::Target, t, k=0)
    W = Float64(T.st["omega"])
    k == 0 && return 1 - cos(W * t)
    k == 1 && return W * sin(W * t)
    k == 2 && return W^2 * cos(W * t)
    error("S derivative $k")
end

"Mid-surface displacement (u, v, w) of the plate target at (x, y)."
function plate_displacement(T::Target, x, y, t, k=0)
    b, c = T.span, T.chord
    xb = T.pn * c
    eta = y / b
    th0 = Float64(T.st["theta0"]); au = Float64(T.st["a_u"])
    s = S(T, t, k)
    shape = get(T.st, "shape", "twist")
    if shape == "p2_bending"
        return (au * b * eta^2 * s, 0.0, th0 * b * eta^2 * s)
    end
    if shape == "finite_twist" || shape == "finite_twist_cosine"
        # finite twist of straight chord sections (target.py _finite_state): phi = th0 Z S(t)
        Z = shape == "finite_twist" ? eta^2 : 1 - cos(0.5pi * eta)
        p0, p1, p2 = th0 * Z * S(T, t, 0), th0 * Z * S(T, t, 1), th0 * Z * S(T, t, 2)
        c, sn = cos(p0), sin(p0)
        g = (c - 1, -sn * p1, -c * p1^2 - sn * p2)[k + 1]
        h = (-sn, -c * p1, sn * p1^2 - c * p2)[k + 1]
        return ((x - xb) * g + au * (x - xb) * Z * s, 0.0, (x - xb) * h)
    end
    return (au * (x - xb) * eta^2 * s, 0.0, -(x - xb) * th0 * eta^2 * s)
end

function surface_point(T::Target, x, y, t, k=0)
    u, v, w = plate_displacement(T, x, y, t, k)
    k == 0 && return [x + u, y + v, w]
    return [u, v, w]
end

function chord_point(T::Target, xi, y, t, k=0)
    le = surface_point(T, 0.0, y, t, k)
    te = surface_point(T, T.chord, y, t, k)
    return (1 - xi) .* le .+ xi .* te
end

bv_point(T::Target, y, t) = chord_point(T, T.pn, y, t)
leg_vector(T::Target, y, t) = chord_point(T, 1.0, y, t) .- chord_point(T, T.pn, y, t)

function gamma_time(T::Target, t, k=0)
    G0 = Float64(T.circ["G0"]); a = Float64(T.circ["a"])
    W = Float64(T.circ["omega"]); ph = Float64(T.circ["phase"])
    k == 0 && return G0 * (1 + a * sin(W * t + ph))
    k == 1 && return G0 * a * W * cos(W * t + ph)
    error("gamma_time derivative $k")
end

function gamma_shape(T::Target, y, k=0)
    b = T.span; beta = Float64(T.circ["beta"])
    eta = y / b
    s, c = sin(pi * eta), cos(pi * eta)
    f = s * s; fe = 2pi * s * c
    lin = 1 + beta * eta
    k == 0 && return f * lin
    k == 1 && return (fe * lin + f * beta) / b
    error("gamma_shape derivative $k")
end

gamma(T::Target, y, t; kt=0, ky=0) = gamma_time(T, t, kt) * gamma_shape(T, y, ky)

# -------------------------------------------------------------------- ring
ring_center(T::Target, t) = T.ring_c0 .+ T.ring_uc .* t

function ring_moment(T::Target, t, k=0)
    A = Float64.(T.ring["moment_amplitude"]); W = Float64(T.ring["moment_omega"])
    ph = Float64.(T.ring["moment_phase"])
    k == 0 && return [A[1] * cos(W * t + ph[1]), A[2] * sin(W * t + ph[2]), A[3]]
    return [-A[1] * W * sin(W * t + ph[1]), A[2] * W * cos(W * t + ph[2]), 0.0]
end

function ring_profile(T::Target, s)
    rho0 = Float64(T.ring["rho0"]); R = Float64(T.ring["radius"])
    R2 = R * R
    z = s / R2
    Pc = 1/3 - 4/5 + 6/7 - 4/9 + 1/11
    C = rho0 * R^3 * Pc
    if z < 1
        one = 1 - z
        rho = rho0 * one^4
        rho_s = -4rho0 * one^3 / R2
        rho_ss = 12rho0 * one^2 / R2^2
        F = rho0 * (1/3 - 4/5 * z + 6/7 * z^2 - 4/9 * z^3 + 1/11 * z^4)
        F_s = rho0 * (-4/5 + 12/7 * z - 4/3 * z^2 + 4/11 * z^3) / R2
        E = rho0 / R2 * (-8/5 + 24/7 * z - 8/3 * z^2 + 8/11 * z^3)
        E_s = rho0 / R2^2 * (24/7 - 16/3 * z + 24/11 * z^2)
    else
        rho = rho_s = rho_ss = 0.0
        F = C * s^-1.5; F_s = -1.5C * s^-2.5
        E = -3C * s^-2.5; E_s = 7.5C * s^-3.5
    end
    return rho, rho_s, rho_ss, rho - F, rho_s - F_s, E, E_s
end

"Ring velocity u, Jacobian J[i,j]=du_i/dx_j, omega, grad omega G[i,j]=d_j w_i, d_t omega."
function ring_fields(T::Target, X, t)
    x = X .- ring_center(T, t)
    m = ring_moment(T, t); md = ring_moment(T, t, 1)
    s = dot(x, x)
    rho, rho_s, rho_ss, P, P_s, E, E_s = ring_profile(T, s)
    xm = dot(x, m)
    u = P .* m .- (E * xm) .* x
    J = 2P_s .* (m * x') .- 2E_s * xm .* (x * x') .- E .* (x * m' .+ xm .* Matrix(1.0I, 3, 3))
    xcm = cross(x, m)
    om = 2rho_s .* xcm
    A = [0.0 m[3] -m[2]; -m[3] 0.0 m[1]; m[2] -m[1] 0.0]
    G = 4rho_ss .* (xcm * x') .+ 2rho_s .* A
    dtw = -(G * T.ring_uc) .+ 2rho_s .* cross(x, md)
    return u, J, om, G, dtw
end

# --------------------------------------------- continuum static wing field
"Continuum limit of FLOWUnsteady's static particles (bound line + leg blobs)."
function static_sources(T::Target, t)
    T.include_wing || return zeros(0, 3), zeros(0, 3)
    n = length(T.qy)
    X = zeros(2n, 3); V = zeros(2n, 3)
    for k in 1:n
        y = T.qy[k]; w = T.qw[k]
        bv = bv_point(T, y, t); d = leg_vector(T, y, t)
        X[k, :] .= bv; V[k, :] .= (gamma(T, y, t) * w) .* [0.0, 1.0, 0.0]
        X[n+k, :] .= bv .+ 0.5 .* d; V[n+k, :] .= (-gamma(T, y, t; ky=1) * w) .* d
    end
    return X, V
end

"Gaussian-erf regularized Biot-Savart velocity and Jacobian (FLOWVPM kernel)."
function regularized_field(X, sX, sV, sigma)
    u = zeros(3); J = zeros(3, 3)
    @inbounds for k in 1:size(sX, 1)
        r1 = X[1] - sX[k, 1]; r2 = X[2] - sX[k, 2]; r3 = X[3] - sX[k, 3]
        rn = sqrt(r1^2 + r2^2 + r3^2)
        g, dg = vpm.g_dgdr_gauserf(rn / sigma)
        q = g / (FOUR_PI * rn^3)
        dq = dg / sigma / (FOUR_PI * rn^3) - 3g / (FOUR_PI * rn^4)
        v1, v2, v3 = sV[k, 1], sV[k, 2], sV[k, 3]
        c1 = v2 * r3 - v3 * r2; c2 = v3 * r1 - v1 * r3; c3 = v1 * r2 - v2 * r1
        u[1] += q * c1; u[2] += q * c2; u[3] += q * c3
        a = dq / rn
        J[1, 1] += a * c1 * r1; J[1, 2] += a * c1 * r2 + q * (-v3); J[1, 3] += a * c1 * r3 + q * v2
        J[2, 1] += a * c2 * r1 + q * v3; J[2, 2] += a * c2 * r2; J[2, 3] += a * c2 * r3 + q * (-v1)
        J[3, 1] += a * c3 * r1 + q * (-v2); J[3, 2] += a * c3 * r2 + q * v1; J[3, 3] += a * c3 * r3
    end
    return u, J
end

"Target velocity, Jacobian, omega, vorticity source s_omega and rVPM Z* at X."
function vpm_state(T::Target, X, t, statics)
    uw, Jw, om, G, dtw = ring_fields(T, X, t)
    ub, Jb = regularized_field(X, statics[1], statics[2], T.sigma_surface)
    u = T.uinf .+ uw .+ ub
    J = Jw .+ Jb
    s = dtw .+ G * u .- transpose(J) * om
    om2 = dot(om, om)
    Z = om2 > 0 ? 0.2 * dot(om, J * om) / om2 : 0.0
    return (u=u, J=J, omega=om, s=s, Z=Z)
end

# ------------------------------------------------------------- MMS runtime
mutable struct Runtime
    target::Target
    manifest::Dict{String,Any}
    dt::Float64
    nsteps::Int
    h::Float64
    vol::Float64
    sigma0::Float64
    rstar::Matrix{Float64}          # (nsteps, n_span)
    first_dynamic::Int
    n_seeded::Int
    statics_time::Float64
    statics::Tuple{Matrix{Float64},Matrix{Float64}}
    out_io::Union{Nothing,IO}
    grid::Vector{Vector{Float64}}
    output_every::Int
    seeded::Bool
    stage_rows::Vector{NamedTuple}
    fluid_variant::String
    grid_steps::Vector{Int}     # callbacks at which the Eulerian grid is reconstructed
end

const RT = Ref{Union{Nothing,Runtime}}(nothing)

function load_runtime(path::AbstractString)
    m = todict(JSON.parsefile(path))
    T = Target(m["target"])
    lev = m["level"]
    h = Float64(lev["h"]); lam = Float64(lev["lambda"])
    rs = m["tables"]["r_star"]
    rstar = reduce(vcat, (reshape(Float64.(row), 1, :) for row in rs))
    grid = [Float64.(p) for p in m["grid"]["points"]]
    io = open(m["paths"]["fluid_history"], "w")
    rt = Runtime(T, m, Float64(lev["dt"]), Int(lev["nsteps"]), h, h^3, lam * h, rstar, 0, 0, NaN,
                 (zeros(0, 3), zeros(0, 3)), io, grid, Int(m["output_every"]), false, NamedTuple[],
                 String(get(m, "variant", "two_way")), Int.(m["grid_steps"]))
    RT[] = rt
    return rt
end

"Particle lattice covering the ring support plus a drift margin at t = 0."
function lattice_points(rt::Runtime)
    T = rt.target
    c = ring_center(T, 0.0)
    Rs = Float64(T.ring["radius"]) + Float64(T.ring["seed_margin"])
    h = rt.h
    n = ceil(Int, Rs / h) + 1
    pts = Vector{Vector{Float64}}()
    for i in -n:n, j in -n:n, k in -n:n
        x = c .+ h .* [i + 0.5, j + 0.5, k + 0.5]
        norm(x .- c) <= Rs && push!(pts, x)
    end
    return pts
end

function seed!(rt::Runtime, pfield)
    rt.seeded && return nothing
    T = rt.target
    rt.first_dynamic = vpm.get_np(pfield) + 1
    for x in lattice_points(rt)
        om = ring_fields(T, x, 0.0)[3]
        vpm.add_particle(pfield, x, om .* rt.vol, rt.sigma0; vol=rt.vol, circulation=norm(om) * rt.vol)
    end
    rt.n_seeded = vpm.get_np(pfield) - rt.first_dynamic + 1
    rt.seeded = true
    println("MMS: seeded $(rt.n_seeded) rVPM particles (h=$(rt.h), sigma=$(rt.sigma0), vol=$(rt.vol))")
    return nothing
end

function statics_at!(rt::Runtime, t)
    if !(rt.statics_time == t)
        rt.statics = static_sources(rt.target, t)
        rt.statics_time = t
    end
    return rt.statics
end

"Stage source for MMSRK3StateSource: full rVPM state (Gamma, sigma); no position source."
function particle_source(particle, stage_time)
    rt = RT[]
    T = rt.target
    st = statics_at!(rt, Float64(stage_time))
    X = Float64.(vpm.get_X(particle))
    s = vpm_state(T, X, Float64(stage_time), st)
    sigma = vpm.get_sigma(particle)[]
    return (position=zeros(3),
            circulation=rt.vol .* (s.s .+ 3s.Z .* s.omega),
            core=sigma * s.Z)
end

# ----------------------------------------------------------- VLM BC source
"Install the manufactured no-penetration source into FLOWUnsteady's wake-coupled RHS."
function install_bc_source!(wing_ref_getter)
    @eval uns function _extraVinf2(i, t; wing=nothing)
        if wing == nothing; error("Logic error!"); end
        base = wing.sol["Vvpm"][i] + wing.sol["Vkin"][i]
        rt = $(@__MODULE__).RT[]
        rt === nothing && return base
        return base .- $(@__MODULE__).bc_correction(rt, $(wing_ref_getter)(), i, t)
    end
    return nothing
end

function cp_normal(w, i)
    cp = [w._xm[i], w._ym[i], w._zm[i]]
    a = [w._xn[i], w._yn[i], w._zn[i]]
    b = [w._xn[i+1], w._yn[i+1], w._zn[i+1]]
    n = cross(cp .- a, b .- a)
    return n ./ norm(n)
end

function step_index(rt::Runtime, t)
    k = round(Int, t / rt.dt)
    abs(k * rt.dt - t) <= 1e-9 * max(rt.dt, 1e-12) + 1e-12 || error("MMS: VLM solve at t=$t is not on the step grid")
    0 <= k < rt.nsteps || error("MMS: no BC source tabulated for t=$t (k=$k)")
    return k + 1
end

bc_correction(rt::Runtime, w, i, t) = rt.rstar[step_index(rt, t), i] .* cp_normal(w, i)

"Re-solve the t=0 circulation with the same wake-coupled operator as later steps."
function initial_solve!(rt::Runtime, system, wing, pfield, Vinf, T0)
    m = vlm.get_m(wing)
    cp = uns._get_Xs(system, "CP"; t=T0)
    ap, a, b, bp = (uns._get_Xs(system, key; t=T0) for key in ("Ap", "A", "B", "Bp"))
    mids = vcat((ap .+ a) ./ 2, (a .+ b) ./ 2, (b .+ bp) ./ 2)
    induced = uns.Vvpm_on_Xs(pfield, vcat(cp, mids); dt=rt.dt)
    vlm._addsolution(system, "Vvpm", induced[1:m]; t=T0)
    vlm._addsolution(system, "Vvpm_ApA", induced[m+1:2m]; t=T0)
    vlm._addsolution(system, "Vvpm_AB", induced[2m+1:3m]; t=T0)
    vlm._addsolution(system, "Vvpm_BBp", induced[3m+1:4m]; t=T0)
    vlm._addsolution(system, "Vkin", [zeros(3) for _ in 1:m]; t=T0)
    vlm.solve(system, Vinf; t=T0, extraVinf=uns._extraVinf2, keep_sol=true, vortexsheet=(X, t) -> zeros(3))
    return copy(system.sol["Gamma"])
end

# ------------------------------------------------------------- diagnostics
function eulerian_fields(rt::Runtime, pfield, system, sigma_vlm_surf)
    pts = rt.grid
    u_dyn = uns.Vvpm_on_Xs(pfield, pts; dt=rt.dt)
    u_tot = uns.Vvpm_on_Xs(pfield, pts; dt=rt.dt,
        static_particles_fun=(pf, args...) -> uns._static_particles(pf, system, sigma_vlm_surf))
    # Vorticity by FLOWVPM's direct zeta sum over the dynamic particles only.
    np0 = vpm.get_np(pfield)
    for x in pts
        vpm.add_particle(pfield, x, zeros(3), 1.0e-6; vol=0.0, circulation=0.0)
    end
    probes = vpm.iterator(pfield; start_i=np0 + 1, end_i=vpm.get_np(pfield))
    for P in probes
        vpm.get_J(P)[1:3] .= 0
    end
    sources = vpm.iterator(pfield; start_i=rt.first_dynamic, end_i=rt.first_dynamic + rt.n_seeded - 1)
    vpm.zeta_direct(sources, probes, pfield.kernel.zeta)
    om = [Float64.(vpm.get_J(P)[1:3]) for P in probes]
    for i in vpm.get_np(pfield):-1:(np0 + 1)
        vpm.remove_particle(pfield, i)
    end
    return u_dyn, u_tot, om
end

function particle_summary(rt::Runtime, pfield)
    np = vpm.get_np(pfield)
    ndyn = count(i -> !vpm.is_static(vpm.get_particle(pfield, i)), 1:np)
    sig = [vpm.get_sigma(vpm.get_particle(pfield, i))[] for i in rt.first_dynamic:(rt.first_dynamic + rt.n_seeded - 1)]
    return Dict("particle_count" => np, "dynamic_count" => ndyn, "seeded" => rt.n_seeded,
                "sigma_min" => minimum(sig), "sigma_max" => maximum(sig), "sigma_mean" => sum(sig) / length(sig))
end

function record!(rt::Runtime, step, T, pfield, system, wing, force_raw, gamma_now, sigma_vlm_surf, Vinf)
    m = vlm.get_m(wing)
    rec = Dict{String,Any}(
        "step" => step, "time_s" => T,
        "gamma" => Float64.(gamma_now),
        "force" => [Float64.(f) for f in force_raw],
        "cp" => [[wing._xm[i], wing._ym[i], wing._zm[i]] for i in 1:m],
        "bv_nodes" => [[wing._xn[i], wing._yn[i], wing._zn[i]] for i in 1:m+1],
        "le_nodes" => [[wing._xlwingdcr[i], wing._ywingdcr[i], wing._zlwingdcr[i]] for i in eachindex(wing._xlwingdcr)],
        "te_nodes" => [[wing._xtwingdcr[i], wing._ywingdcr[i], wing._ztwingdcr[i]] for i in eachindex(wing._xtwingdcr)],
        "vvpm_cp" => haskey(system.sol, "Vvpm") ? [Float64.(v) for v in system.sol["Vvpm"]] : nothing,
        "vkin_cp" => haskey(system.sol, "Vkin") ? [Float64.(v) for v in system.sol["Vkin"]] : nothing,
        "particles" => particle_summary(rt, pfield),
    )
    if step in rt.grid_steps
        u_dyn, u_tot, om = eulerian_fields(rt, pfield, system, sigma_vlm_surf)
        rec["grid_u_dynamic"] = [Float64.(v) for v in u_dyn]
        rec["grid_u_total"] = [Float64.(v) .+ Float64.(Vinf(rt.grid[i], T)) for (i, v) in enumerate(u_tot)]
        rec["grid_omega"] = om
    end
    println(rt.out_io, JSON.json(rec))
    flush(rt.out_io)
    return nothing
end

function finish!(rt::Runtime)
    rt.out_io === nothing || close(rt.out_io)
    rt.out_io = nothing
end

"Runtime for the free-space VPM study (no VLM, no socket, no BC source)."
function standalone_runtime(T::Target, h, lam, dt, nsteps)
    rt = Runtime(T, Dict{String,Any}(), dt, nsteps, h, h^3, lam * h, zeros(nsteps, 1), 0, 0, NaN,
                 (zeros(0, 3), zeros(0, 3)), nothing, Vector{Float64}[], 1, false, NamedTuple[], "free_space", Int[])
    RT[] = rt
    return rt
end

"Velocity (particles only) and vorticity at probe points with FLOWVPM's direct kernels."
function probe_fields(rt::Runtime, pfield, pts)
    u = uns.Vvpm_on_Xs(pfield, pts; dt=rt.dt)
    np0 = vpm.get_np(pfield)
    for x in pts
        vpm.add_particle(pfield, x, zeros(3), 1.0e-6; vol=0.0, circulation=0.0)
    end
    probes = vpm.iterator(pfield; start_i=np0 + 1, end_i=vpm.get_np(pfield))
    for P in probes
        vpm.get_J(P)[1:3] .= 0
    end
    sources = vpm.iterator(pfield; start_i=rt.first_dynamic, end_i=rt.first_dynamic + rt.n_seeded - 1)
    vpm.zeta_direct(sources, probes, pfield.kernel.zeta)
    om = [Float64.(vpm.get_J(P)[1:3]) for P in probes]
    for i in vpm.get_np(pfield):-1:(np0 + 1)
        vpm.remove_particle(pfield, i)
    end
    return [Float64.(v) for v in u], om
end

# --------------------------------------------- self-test against target.py
function selftest(manifest_path, request_path, out_path)
    m = todict(JSON.parsefile(manifest_path))
    T = Target(m["target"])
    req = todict(JSON.parsefile(request_path))
    t = Float64(req["t"])
    st = static_sources(T, t)
    rows = Dict{String,Any}[]
    for p in req["points"]
        X = Float64.(p)
        s = vpm_state(T, X, t, st)
        push!(rows, Dict("u" => s.u, "J" => [s.J[i, :] for i in 1:3], "omega" => s.omega, "s" => s.s, "Z" => s.Z))
    end
    open(out_path, "w") do io
        JSON.print(io, Dict("rows" => rows, "bv" => bv_point(T, 0.37, t), "leg" => leg_vector(T, 0.37, t),
                            "gamma" => gamma(T, 0.37, t), "gamma_y" => gamma(T, 0.37, t; ky=1)))
    end
end

end # module

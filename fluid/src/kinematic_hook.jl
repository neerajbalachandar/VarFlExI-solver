# Structural motion -> fluid kinematics (audit F2).
#
# FLOWUnsteady's step is:  VPM advance -> nextstep_kinematic (snapshot
# prev_vlm_system / prev_wake_system = current geometry) -> precalculations
# (Vkin = -(X_cur - X_prev)/dt at the control points) -> shed -> solve ->
# extra_runtime_function (our coupling callback).
#
# The coupling callback receives the deformed geometry for the next step. If it
# moved the wing immediately, the next snapshot would already contain the new
# geometry, so X_prev == X_cur and Vkin == 0: the no-penetration condition would
# never see the plate velocity and the trailing-edge shedding would ignore the
# trailing-edge motion. Instead the callback stores the geometry, and this hook
# applies it right AFTER FLOWUnsteady has taken its snapshot. Then
#     Vkin^{n+1} = -(X^{n+1} - X^n)/dt
# at the control points (first-order backward difference, the same discrete
# surface velocity FLOWUnsteady's Kutta-Joukowski force uses), and the shed
# wake uses the true trailing-edge displacement.

const FSI_KINEMATIC_HOOK = Ref{Any}(nothing)   # (vehicle, f) or nothing

function uns.nextstep_kinematic(self::uns.UVLMVehicle, dt)
    invoke(uns.nextstep_kinematic, Tuple{uns.AbstractVLMVehicle, Any}, self, dt)
    hook = FSI_KINEMATIC_HOOK[]
    if hook !== nothing && hook[1] === self
        hook[2]()
    end
    return nothing
end

"""Register `f` to run after FLOWUnsteady snapshots the previous geometry of `vehicle`."""
register_kinematic_hook!(vehicle, f) = (FSI_KINEMATIC_HOOK[] = (vehicle, f); nothing)

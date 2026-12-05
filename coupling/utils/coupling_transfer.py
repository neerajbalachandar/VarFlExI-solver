from dolfin import *
import numpy as np
from time import perf_counter
from scipy.spatial import cKDTree

from .common_refinement_mesh import CommonRefinementMesh
from .line_transfer import LineLoadOperator, TraceEvaluation, p2_trace
from .rbf_transfer import RBFInterpolation, RBFTransfer, ShepardFilter


class CouplingTransfer:
    """Coupling-side geometry, sampling, and transfer operators."""

    def __init__(
        self,
        domain,
        model,
        eta_span_comm,
        eta_cp,
        force_transfer_mode="rbf",
        eta_force=None,
        displacement_transfer_mode="rbf",
        crm_moment_conservative=True,
        rbf_radius=0.08,
        crm_mixed_moment_constraint=False,
        line_trace_degree=2,
        rbf_source_space="cg1",
        rbf_neighbors=24,
        max_abs_force_component=None,
        edge_eval_xi_eps=1.0e-6,
        work_conservative_mode=True,
        enforce_chord_projection=False,
        enforce_span_projection=False,
        debug_io=False,
    ):
        self.domain = domain
        self.model = model
        self.force_transfer_mode = str(force_transfer_mode).strip().lower()
        if self.force_transfer_mode not in ("crm", "rbf", "line_mccrm"):
            raise ValueError(
                f"Unsupported force_transfer_mode '{force_transfer_mode}'. "
                "Expected 'crm', 'rbf' or 'line_mccrm'."
            )
        # line_mccrm: consistent line load on the force line (line_transfer.py),
        # assembled on the P2 trace DOFs (line_trace_degree 2) or, for the
        # vertex-only diagnostic, on the CG1 interface DOFs (degree 1).
        self.line_trace_degree = int(line_trace_degree)
        # Source points of the Wendland-C2 RBF interpolant (force and geometry):
        # "cg1" = the interface vertices (default, unchanged); "p2_trace" = the
        # declared P2 trace (vertices AND edge midpoints, TODO 1.5), so RBF loads
        # are inserted on the same P2 DOFs as line_mccrm and RBF geometry reads
        # the P2 nodal values.
        self.rbf_source_space = str(rbf_source_space).strip().lower()
        if self.rbf_source_space not in ("cg1", "p2_trace"):
            raise ValueError(f"Unsupported rbf_source_space '{rbf_source_space}'. Expected 'cg1' or 'p2_trace'.")
        self.displacement_transfer_mode = str(displacement_transfer_mode).strip().lower()
        if self.displacement_transfer_mode not in ("crm", "rbf", "trace"):
            raise ValueError(
                f"Unsupported displacement_transfer_mode '{displacement_transfer_mode}'. "
                "Expected 'crm', 'rbf' or 'trace'."
            )
        self.crm_moment_conservative = (
            self.force_transfer_mode == "crm" and bool(crm_moment_conservative)
        )
        # Opt-in 4th MC-CRM equality (zero mixed moment about the force point,
        # THEORY.md Theorem 2 / A3). Default off: production MC-CRM unchanged.
        self.crm_mixed_moment_constraint = bool(crm_mixed_moment_constraint)
        if self.crm_mixed_moment_constraint and not self.crm_moment_conservative:
            raise ValueError("crm_mixed_moment_constraint requires force_transfer_mode=crm "
                             "and crm_moment_conservative=true")
        self.eta_span_comm = np.asarray(eta_span_comm, dtype=float).reshape(-1)
        self.eta_cp = float(eta_cp)
        self.eta_cp_comm = np.array([self.eta_cp], dtype=float)
        # Chord fraction at which the aerodynamic panel force acts. The
        # Kutta-Joukowski force of the lifting line acts on the bound vortex
        # (1/4 c); the control point (3/4 c) is only where no-penetration is
        # enforced (audit F4). None keeps the legacy control-point location.
        self.eta_force = self.eta_cp if eta_force is None else float(eta_force)
        self.eta_force_comm = np.array([self.eta_force], dtype=float)
        # Requested RBF support radius; ``self.rbf_radius`` becomes the radius
        # actually used once an RBF operator is built (it is enlarged to at
        # least 3x the structural node spacing, see RBFInterpolation).
        self.rbf_radius_requested = float(rbf_radius)
        self.rbf_radius = float(rbf_radius)
        # Unused since the F15 fix (the RBF is a true interpolant over all
        # interface nodes within the support radius); kept for config compatibility.
        self.rbf_neighbors = int(rbf_neighbors)
        self._rbf_interp = None
        self.max_abs_force_component = (
            None if max_abs_force_component is None else float(max_abs_force_component)
        )
        if self.max_abs_force_component is not None and (
            not np.isfinite(self.max_abs_force_component)
            or self.max_abs_force_component <= 0.0
        ):
            raise ValueError("max_abs_force_component must be positive or null to disable clipping")
        self.edge_eval_xi_eps = float(edge_eval_xi_eps)
        self.work_conservative_mode = bool(work_conservative_mode)
        self.enforce_chord_projection = bool(enforce_chord_projection)
        self.enforce_span_projection = bool(enforce_span_projection)
        self.debug_io = bool(debug_io)

        self.aero_node_ids, self.aero_coords = self.get_aero_surface_node_ids()
        self.interface_node_ids, self.interface_coords, self.interface_tree = (
            self._build_interface_sets()
        )
        self.cp_targets = self.domain.build_spanwise_targets(self.eta_span_comm, self.eta_cp, xi_eps=0.0)
        self.force_targets = self.domain.build_spanwise_targets(self.eta_span_comm, self.eta_force, xi_eps=0.0)
        self.unsteady_force_targets = self.domain.build_spanwise_targets(self.eta_span_comm, 0.5, xi_eps=0.0)
        # Parent-space DOFs of (u_x, u_y, w) at each interface node, matched by
        # coordinate (audit F9: indexing the per-component dofmap arrays with
        # node ids of the collapsed w space mis-mapped some nodes).
        self.interface_dofs = self._build_interface_dofs()
        self.rbf_trace_dofs = None
        if self.rbf_source_space == "p2_trace":
            rbf_coords, self.rbf_trace_dofs, _, _ = p2_trace(self.model)
            self.rbf_source_coords = np.asarray(rbf_coords, dtype=float)[:, :2]
        else:
            self.rbf_source_coords = self.interface_coords[:, :2]
        self.le_targets = self.domain.build_spanwise_targets(self.eta_span_comm, 0.0, xi_eps=0.0)
        self.te_targets = self.domain.build_spanwise_targets(self.eta_span_comm, 1.0, xi_eps=0.0)

        # Geometry transfer is intentionally separate from force transfer (it is
        # NOT the transpose of the load operator): the structural interface
        # displacements are mapped to the aerodynamic LE/TE stations either by
        # a 1-D common-refinement average along the edge lines (crm) or by RBF
        # interpolation of the nodal values (rbf). Interface work conservation
        # of this pairing is analysed in studies/work_conservation/THEORY.md.
        # (geometry_common_*_targets are the legacy near-edge sampling points.)
        self.geometry_common_le_targets = self.domain.build_spanwise_targets(
            self.eta_span_comm, 0.0, xi_eps=self.edge_eval_xi_eps
        )
        self.geometry_common_te_targets = self.domain.build_spanwise_targets(
            self.eta_span_comm, 1.0, xi_eps=self.edge_eval_xi_eps
        )
        self.geometry_common_targets = np.vstack(
            (self.geometry_common_le_targets, self.geometry_common_te_targets)
        )
        self.geometry_aero_targets = np.vstack((self.le_targets, self.te_targets))
        self.crm_backend = CommonRefinementMesh(self.domain, self.eta_span_comm)
        self.geometry_nbr_ids = None
        self.geometry_nbr_w = None
        self.geometry_rbf_H = None
        self.geometry_crm_le = None
        self.geometry_crm_te = None
        self.geometry_crm_le_lengths = None
        self.geometry_crm_te_lengths = None
        self.geometry_rbf_setup_time = 0.0
        self.geometry_crm_setup_time = 0.0
        self.geometry_trace = None
        t_geometry_setup = perf_counter()
        if self.displacement_transfer_mode == "trace":
            # Exact evaluation of the P2 plate field at the LE/TE stations: the
            # geometry map uses the same declared trace space as line_mccrm loads.
            self.geometry_trace = TraceEvaluation(self.model, self.geometry_aero_targets[:, :2])
            self.geometry_crm_setup_time = perf_counter() - t_geometry_setup
        elif self.displacement_transfer_mode == "rbf":
            # True RBF interpolation (Wendland C2 + linear polynomial) of the
            # interface nodal displacements, evaluated at the aerodynamic LE/TE
            # stations (audit F15: this used to be a Shepard filter between
            # two nearly coincident LE/TE point sets).
            self.geometry_rbf_H = self.rbf_interpolation().evaluation_matrix(
                self.geometry_aero_targets[:, :2]
            )
            self.geometry_rbf_setup_time = perf_counter() - t_geometry_setup
        else:
            # The 1-D CRM integrates the CG1 field along the physical LE/TE
            # (the mesh boundary) exactly: no inward offset is needed for an
            # integral (edge_eval_xi_eps only concerns point evaluation of the
            # P2 field, the legacy geometry_common_* targets). The former
            # offset of 1e-6 c showed up as a 1.6e-7 rigid-rotation work defect.
            # Coverage of every segment is checked inside the builder.
            self.geometry_crm_le, self.geometry_crm_le_lengths = (
                self.crm_backend.build_edge_common_refinement_operator(0.0, xi_eps=0.0)
            )
            self.geometry_crm_te, self.geometry_crm_te_lengths = (
                self.crm_backend.build_edge_common_refinement_operator(1.0, xi_eps=0.0)
            )
            self.geometry_crm_setup_time = perf_counter() - t_geometry_setup

        self.rbf_backend = None
        self.crm_transfer_matrix = None
        self.crm_panel_areas = None
        self.crm_panel_polys = None
        self.nbr_ids = None
        self.nbr_w = None
        self.A_diag = np.ones((self.cp_targets.shape[0],), dtype=float)
        self.S_lumped = None
        self.crm_setup_time = 0.0
        self.crm_moment_operator_stats = None
        self.rbf_setup_time = 0.0
        self.line_operator = None
        self.line_setup_time = 0.0
        # Declared load trace: the points/DOFs on which nodal loads live.
        # crm / rbf: the CG1 interface vertices (unchanged); line_mccrm: P2 trace.
        self.load_trace_dofs = self.interface_dofs
        self.load_coords = self.interface_coords[:, :2].copy()

        if self.force_transfer_mode == "line_mccrm":
            t_setup = perf_counter()
            self.line_operator = LineLoadOperator(
                self.domain, self.model, self.crm_backend.span_edges_from_stations(),
                self.force_targets, self.eta_force, degree=self.line_trace_degree,
                interface_dofs=self.interface_dofs, interface_coords=self.interface_coords)
            self.load_trace_dofs = self.line_operator.trace_dofs
            self.load_coords = self.line_operator.trace_coords.copy()
            self.line_setup_time = perf_counter() - t_setup
            self.crm_setup_time = self.line_setup_time
        elif self.force_transfer_mode == "crm":
            t_setup = perf_counter()
            self.crm_transfer_matrix, self.crm_panel_areas, self.crm_panel_polys = (
                self.crm_backend.build_common_refinement_operator()
            )
            self.crm_plain_transfer_matrix = self.crm_transfer_matrix
            if self.crm_moment_conservative:
                self.crm_transfer_matrix, self.crm_moment_operator_stats = (
                    self.crm_backend.build_moment_constrained_operator(
                        self.crm_transfer_matrix,
                        self.crm_panel_areas,
                        self.force_targets[:, :2],
                        self.crm_backend.force_dof_coords,
                        mixed_moment_constraint=self.crm_mixed_moment_constraint,
                    )
                )
            self.crm_setup_time = perf_counter() - t_setup
        else:
            t_setup = perf_counter()
            # Conservative RBF: nodal loads = H^T F with H the RBF interpolation
            # from the interface nodes to the force points (audit F15).
            self.rbf_backend = RBFTransfer(
                self.force_targets[:, :2],
                self.rbf_source_coords,
                self.rbf_radius,
                n_neighbors=self.rbf_neighbors,
                A_diag=self.A_diag,
                interpolation=self.rbf_interpolation(),
            )
            self.nbr_ids = self.rbf_backend.nbr_ids
            self.nbr_w = self.rbf_backend.nbr_w
            self.S_lumped = self.rbf_backend.S_lumped
            if self.rbf_source_space == "p2_trace":
                self.load_trace_dofs = self.rbf_trace_dofs
                self.load_coords = self.rbf_source_coords.copy()
            self.rbf_setup_time = perf_counter() - t_setup
        self._unsteady_transfer = None

    def rbf_interpolation(self):
        """Shared RBF interpolation over the interface nodes (one factorisation)."""
        if self._rbf_interp is None:
            self._rbf_interp = RBFInterpolation(self.rbf_source_coords, self.rbf_radius_requested)
            self.rbf_radius = self._rbf_interp.radius
            if self.rbf_radius > self.rbf_radius_requested:
                print(f"RBF transfer: support radius enlarged from {self.rbf_radius_requested:.4g} m to "
                      f"{self.rbf_radius:.4g} m (3x node spacing {self._rbf_interp.node_spacing:.4g} m)")
        return self._rbf_interp

    def _build_interface_dofs(self):
        V = self.model.V
        gdim = self.domain.mesh.geometry().dim()
        X = V.tabulate_dof_coordinates().reshape((-1, gdim))
        out = []
        for path in ((0, 0), (0, 1), (1,)):
            S = V
            for k in path:
                S = S.sub(k)
            dofs = np.asarray(S.dofmap().dofs(), dtype=np.int64)
            dist, loc = cKDTree(X[dofs, :2]).query(self.interface_coords[:, :2], k=1)
            if dist.max() > 1.0e-10:
                raise RuntimeError(
                    f"interface DOF map for sub-space {path}: coordinate mismatch {dist.max():.3e}")
            out.append(dofs[loc])
        return tuple(out)


    def get_aero_surface_node_ids(self):
        v_w = self.model.V.sub(1).collapse()
        coords_v = v_w.tabulate_dof_coordinates().reshape((-1, 2))
        ids = []
        for i_node, X in enumerate(coords_v):
            y_val = X[1]
            if 0.0 <= y_val <= self.domain.span:
                ids.append(i_node)
        return np.asarray(ids, dtype=np.int64), coords_v

    def _build_interface_sets(self):
        crm_space = FunctionSpace(self.domain.mesh, "CG", 1)
        crm_coords = crm_space.tabulate_dof_coordinates().reshape((-1, 2))
        crm_tree = cKDTree(self.aero_coords)
        crm_dist, interface_node_ids = crm_tree.query(crm_coords, k=1)
        interface_node_ids = np.asarray(interface_node_ids, dtype=np.int64)
        if np.max(crm_dist) > 1.0e-10:
            raise RuntimeError(
                f"CRM vertex-to-solid dof mapping failed: max mismatch={np.max(crm_dist):.3e}"
            )
        interface_coords = self.aero_coords[interface_node_ids]
        interface_tree = cKDTree(interface_coords)
        return interface_node_ids, interface_coords, interface_tree

    @staticmethod
    def as_eta_array(values, n):
        if values is None:
            return np.linspace(0.0, 1.0, n)
        arr = np.asarray(values, dtype=float).reshape(-1)
        if len(arr) != n:
            return np.linspace(0.0, 1.0, n)
        if n > 1:
            arr = np.clip(arr, 0.0, 1.0)
            arr = np.maximum.accumulate(arr)
            if arr[-1] > 0.0:
                arr = arr / arr[-1]
        return arr

    @staticmethod
    def interp_profile(x_src, vals_src, x_dst):
        x_src = np.asarray(x_src, dtype=float).reshape(-1)
        vals_src = np.asarray(vals_src, dtype=float)
        x_dst = np.asarray(x_dst, dtype=float).reshape(-1)
        if vals_src.ndim == 1:
            vals_src = vals_src.reshape(-1, 1)
        if len(x_src) == 0 or vals_src.shape[0] == 0:
            return np.zeros((len(x_dst), vals_src.shape[1]), dtype=float)
        if len(x_src) == 1:
            return np.repeat(vals_src[:1, :], len(x_dst), axis=0)
        out = np.zeros((len(x_dst), vals_src.shape[1]), dtype=float)
        for c_idx in range(vals_src.shape[1]):
            out[:, c_idx] = np.interp(x_dst, x_src, vals_src[:, c_idx])
        return out

    def resample_forces_to_shape(
        self,
        forces,
        n_span_out,
        n_chord_out,
        eta_span_in=None,
        eta_chord_in=None,
        eta_span_out=None,
        eta_chord_out=None,
    ):
        forces = np.asarray(forces, dtype=float).reshape(-1, 3)
        n_out = n_span_out * n_chord_out
        if len(forces) == 0:
            return np.zeros((n_out, 3), dtype=float)

        eta_span_out = self.as_eta_array(eta_span_out, n_span_out)
        eta_chord_out = self.as_eta_array(eta_chord_out, n_chord_out)

        n_in = len(forces)
        if eta_span_in is None or eta_chord_in is None:
            if n_in == n_out:
                return forces
            if n_in == 1:
                return np.repeat(forces[:1], n_out, axis=0)
            s_in = np.linspace(0.0, 1.0, n_in)
            s_out = np.linspace(0.0, 1.0, n_out)
            return self.interp_profile(s_in, forces, s_out)

        eta_span_in = np.asarray(eta_span_in, dtype=float).reshape(-1)
        eta_chord_in = np.asarray(eta_chord_in, dtype=float).reshape(-1)
        n_span_in = len(eta_span_in)
        n_chord_in = len(eta_chord_in)
        if n_span_in == 0 or n_chord_in == 0:
            return np.zeros((n_out, 3), dtype=float)
        if n_in != n_span_in * n_chord_in:
            return self.resample_forces_to_shape(forces, n_span_out, n_chord_out)

        grid_in = forces.reshape((n_span_in, n_chord_in, 3))
        eta_span_in = self.as_eta_array(eta_span_in, n_span_in)
        eta_chord_in = self.as_eta_array(eta_chord_in, n_chord_in)

        grid_span = np.zeros((n_span_out, n_chord_in, 3), dtype=float)
        for j_idx in range(n_chord_in):
            grid_span[:, j_idx, :] = self.interp_profile(
                eta_span_in, grid_in[:, j_idx, :], eta_span_out
            )

        grid_out = np.zeros((n_span_out, n_chord_out, 3), dtype=float)
        for i_idx in range(n_span_out):
            grid_out[i_idx, :, :] = self.interp_profile(
                eta_chord_in, grid_span[i_idx, :, :], eta_chord_out
            )

        return grid_out.reshape((n_out, 3))

    def limit_force_components(self, forces):
        forces = np.asarray(forces, dtype=float)
        if not np.all(np.isfinite(forces)):
            raise RuntimeError("Non-finite aerodynamic force received during force transfer")
        if self.max_abs_force_component is None:
            return forces
        # A silent clip would change the load without telling anyone; stop
        # instead (damping inventory S11).
        peak = float(np.max(np.abs(forces))) if forces.size else 0.0
        if peak > self.max_abs_force_component:
            raise RuntimeError(
                f"aerodynamic force component {peak:.3e} N exceeds max_abs_force_component="
                f"{self.max_abs_force_component:.3e} N")
        return forces

    def parse_force_payload(self, data, n_span_out, n_chord_out, eta_span_out, eta_chord_out):
        eta_span_out = self.as_eta_array(eta_span_out, n_span_out)
        eta_chord_out = self.as_eta_array(eta_chord_out, n_chord_out)

        if "n_span" in data and "n_chord" in data and "force" in data:
            n_span_in = int(data.get("n_span", 0))
            n_chord_in = int(data.get("n_chord", 0))
            force_raw = np.asarray(data.get("force", []), dtype=float).reshape(-1, 3)
            indexing = str(data.get("indexing", "span-major"))
            if n_span_in > 0 and n_chord_in > 0 and len(force_raw) == n_span_in * n_chord_in:
                force_grid = np.zeros((n_span_in, n_chord_in, 3), dtype=float)
                k_idx = 0
                if indexing == "span-major":
                    for i_idx in range(n_span_in):
                        for j_idx in range(n_chord_in):
                            force_grid[i_idx, j_idx, :] = force_raw[k_idx, :]
                            k_idx += 1
                elif indexing == "chord-major":
                    for j_idx in range(n_chord_in):
                        for i_idx in range(n_span_in):
                            force_grid[i_idx, j_idx, :] = force_raw[k_idx, :]
                            k_idx += 1
                else:
                    raise RuntimeError(f"Unsupported force indexing '{indexing}'")
                force_raw = force_grid.reshape((-1, 3))
            eta_span_in = (
                self.as_eta_array(data.get("eta_span"), n_span_in) if n_span_in > 0 else None
            )
            eta_chord_in = (
                self.as_eta_array(data.get("eta_chord"), n_chord_in) if n_chord_in > 0 else None
            )
            if n_span_in > 0 and n_chord_in > 0:
                forces = self.resample_forces_to_shape(
                    force_raw,
                    n_span_out,
                    n_chord_out,
                    eta_span_in=eta_span_in,
                    eta_chord_in=eta_chord_in,
                    eta_span_out=eta_span_out,
                    eta_chord_out=eta_chord_out,
                )
                forces = self.limit_force_components(forces)
                return forces, True

        forces_legacy = np.asarray(data.get("force", []), dtype=float).reshape(-1, 3)
        forces = self.resample_forces_to_shape(
            forces_legacy,
            n_span_out,
            n_chord_out,
            eta_span_out=eta_span_out,
            eta_chord_out=eta_chord_out,
        )
        forces = self.limit_force_components(forces)
        return forces, False

    def build_spanwise_targets(self, eta_span_vals, xi_val, xi_eps=0.0):
        return self.domain.build_spanwise_targets(eta_span_vals, xi_val, xi_eps=xi_eps)

    def sample_vector_field_at_targets(self, u_fun, targets_xyz, fallback_tree=None, fallback_vals=None):
        out = np.zeros((targets_xyz.shape[0], 3), dtype=float)
        for k_idx in range(targets_xyz.shape[0]):
            pt = Point(
                float(targets_xyz[k_idx, 0]),
                float(targets_xyz[k_idx, 1]),
                float(targets_xyz[k_idx, 2]),
            )
            try:
                val = u_fun(pt)
                out[k_idx, 0] = float(val[0])
                out[k_idx, 1] = float(val[1])
                out[k_idx, 2] = float(val[2])
            except RuntimeError:
                if fallback_tree is None or fallback_vals is None:
                    continue
                _, idx = fallback_tree.query(targets_xyz[k_idx, :2], k=1)
                out[k_idx, :] = fallback_vals[int(idx), :]
        return out

    def apply_force_transfer(self, forces, forces_unsteady=None):
        """Map panel forces to structural nodal forces.

        ``forces`` is the total panel force. If ``forces_unsteady`` (the part
        acting at mid-chord, e.g. a dGamma/dt term) is given and non-zero, it is
        transferred about the mid-chord and the remainder about eta_force.
        """
        forces = np.asarray(forces, dtype=float).reshape(-1, 3)
        if forces_unsteady is not None:
            fu = np.asarray(forces_unsteady, dtype=float).reshape(-1, 3)
            if np.any(fu != 0.0):
                _, n1 = self._apply_force_transfer_main(forces - fu)
                return None, n1 + self._apply_unsteady_transfer(fu)
        return self._apply_force_transfer_main(forces)

    def _apply_force_transfer_main(self, forces):
        if self.force_transfer_mode == "line_mccrm":
            return None, self.line_operator.apply(forces)
        if self.force_transfer_mode == "crm":
            nodal_forces = self.crm_backend.panel_loads_to_solid_nodal_forces(
                forces, self.crm_transfer_matrix, self.crm_panel_areas
            )
            return None, nodal_forces
        if self.rbf_backend is None:
            raise RuntimeError("RBF backend is not initialized")
        return self.rbf_backend.apply(forces)

    def _apply_unsteady_transfer(self, forces):
        if self._unsteady_transfer is None:
            if self.force_transfer_mode == "line_mccrm":
                self._unsteady_transfer = ("line", LineLoadOperator(
                    self.domain, self.model, self.crm_backend.span_edges_from_stations(),
                    self.unsteady_force_targets, 0.5, degree=self.line_trace_degree,
                    interface_dofs=self.interface_dofs, interface_coords=self.interface_coords))
            elif self.force_transfer_mode == "crm":
                C = self.crm_plain_transfer_matrix
                if self.crm_moment_conservative:
                    C, _ = self.crm_backend.build_moment_constrained_operator(
                        C, self.crm_panel_areas, self.unsteady_force_targets[:, :2],
                        self.crm_backend.force_dof_coords,
                        mixed_moment_constraint=self.crm_mixed_moment_constraint)
                self._unsteady_transfer = ("crm", C)
            else:
                self._unsteady_transfer = ("rbf", RBFTransfer(
                    self.unsteady_force_targets[:, :2], self.rbf_source_coords, self.rbf_radius,
                    n_neighbors=self.rbf_neighbors, A_diag=self.A_diag,
                    interpolation=self.rbf_interpolation()))
        kind, op = self._unsteady_transfer
        if kind == "line":
            return op.apply(forces)
        if kind == "crm":
            return self.crm_backend.panel_loads_to_solid_nodal_forces(forces, op, self.crm_panel_areas)
        return op.apply(forces)[1]

    @staticmethod
    def apply_rbf_interpolation(values, nbr_ids, nbr_w):
        values = np.asarray(values, dtype=float).reshape(-1, 3)
        if values.shape[0] == 0:
            return np.zeros((nbr_ids.shape[0], 3), dtype=float)
        return np.sum(nbr_w[:, :, None] * values[nbr_ids, :], axis=1)

    def apply_geometry_transfer(self, u_fun, fallback_tree=None, fallback_vals=None):
        """Transfer structural LE/TE displacements to aerodynamic geometry."""
        if self.displacement_transfer_mode == "trace":
            gt = self.geometry_trace
            if u_fun is not None:
                q_arr = u_fun.vector().get_local()
                u_tr = np.column_stack([q_arr[gt.trace_dofs[k]] for k in range(3)])
            else:
                u_tr = np.asarray(fallback_vals, dtype=float).reshape(-1, 3)
                if u_tr.shape[0] != gt.E.shape[1]:
                    raise ValueError("trace geometry without u_fun needs displacements on the P2 trace")
            u_aero_geometry = gt.apply(u_tr)
            n_span = len(self.eta_span_comm)
            return u_aero_geometry[:n_span, :], u_aero_geometry[n_span:, :], u_tr, u_aero_geometry
        if self.displacement_transfer_mode == "crm":
            if fallback_vals is None:
                nodal_displacements = self.sample_vector_field_at_targets(
                    u_fun, self.interface_coords, fallback_tree=fallback_tree, fallback_vals=fallback_vals
                )
            else:
                nodal_displacements = np.asarray(fallback_vals, dtype=float).reshape(-1, 3)
            u_le = (self.geometry_crm_le.T @ nodal_displacements) / self.geometry_crm_le_lengths[:, None]
            u_te = (self.geometry_crm_te.T @ nodal_displacements) / self.geometry_crm_te_lengths[:, None]
            u_common = nodal_displacements
            u_aero_geometry = np.vstack((u_le, u_te))
            return u_le, u_te, u_common, u_aero_geometry

        if self.rbf_source_space == "p2_trace":
            # RBF over the P2 trace: nodal values read from the P2 DOFs directly.
            if u_fun is not None:
                q_arr = u_fun.vector().get_local()
                u_common = np.column_stack([q_arr[self.rbf_trace_dofs[k]] for k in range(3)])
            else:
                u_common = np.asarray(fallback_vals, dtype=float).reshape(-1, 3)
                if u_common.shape[0] != self.geometry_rbf_H.shape[1]:
                    raise ValueError("rbf_source_space=p2_trace geometry without u_fun needs P2 trace displacements")
        elif fallback_vals is None:
            u_common = self.sample_vector_field_at_targets(u_fun, self.interface_coords)
        else:
            u_common = np.asarray(fallback_vals, dtype=float).reshape(-1, 3)
        u_aero_geometry = self.geometry_rbf_H @ u_common
        n_span = len(self.eta_span_comm)
        u_le = u_aero_geometry[:n_span, :]
        u_te = u_aero_geometry[n_span:, :]
        return u_le, u_te, u_common, u_aero_geometry

    def cp_displacements_for_force_work(self, nodal_displacements):
        """Return the displacement representation dual to the load transfer.

        This is deliberately not the aerodynamic geometry reconstruction.  It
        is the CP displacement operator whose transpose defines the nodal load
        vector, so that it is the only appropriate displacement for a virtual
        work audit of the load transfer.
        """
        nodal_displacements = np.asarray(nodal_displacements, dtype=float).reshape(-1, 3)
        if self.force_transfer_mode == "line_mccrm":
            # Displacements on the load trace (get_load_trace_displacements).
            return self.line_operator.transpose_apply(nodal_displacements)
        if self.force_transfer_mode == "crm":
            return self.nodal_displacements_to_panel_average(
                nodal_displacements, self.crm_transfer_matrix, self.crm_panel_areas
            )
        return self.rbf_backend.interpolate(nodal_displacements)

    def incremental_work_metrics(
        self, delta_nodal_displacements, aero_forces, nodal_forces, epsilon_reg=1.0e-16
    ):
        """Audit virtual work using the CP/nodal operator pair actually used for loads."""
        def as_vectors(values, name):
            result = np.asarray(values, dtype=float)
            if result.ndim != 2 or result.shape[1] != 3:
                raise ValueError(f"{name} must have shape (n, 3); got {result.shape}")
            if result.shape[0] == 0:
                raise ValueError(f"{name} must contain at least one vector")
            if not np.isfinite(result).all():
                raise ValueError(f"{name} must contain only finite values")
            return result

        if not np.isfinite(float(epsilon_reg)) or float(epsilon_reg) <= 0.0:
            raise ValueError("epsilon_reg must be finite and positive")
        delta_nodal_displacements = as_vectors(delta_nodal_displacements, "delta_nodal_displacements")
        aero_forces = as_vectors(aero_forces, "aero_forces")
        nodal_forces = as_vectors(nodal_forces, "nodal_forces")
        if delta_nodal_displacements.shape != nodal_forces.shape:
            raise ValueError("delta_nodal_displacements and nodal_forces must have the same shape")
        if aero_forces.shape[0] != self.A_diag.shape[0]:
            raise ValueError("aero_forces count does not match the configured panel area vector")
        delta_cp = self.cp_displacements_for_force_work(delta_nodal_displacements)
        if delta_cp.shape != aero_forces.shape:
            raise ValueError("transferred CP displacement and aerodynamic force shapes do not match")
        Wf = float(np.sum(delta_cp * (aero_forces * self.A_diag[:, None])))
        Ws = float(np.sum(delta_nodal_displacements * nodal_forces))
        defect = Wf - Ws
        relative_error = abs(defect) / max(abs(Wf), abs(Ws), float(epsilon_reg))
        return Wf, Ws, defect, relative_error

    @staticmethod
    def wrench_transfer_metrics(aero_coords, aero_forces, solid_coords, nodal_forces,
                                epsilon_reg=1.0e-16, moment_origin=(0.0, 0.0, 0.0)):
        """Return force and moment residuals about a shared inertial origin."""

        def as_xyz(values, name):
            values = np.asarray(values, dtype=float)
            if values.ndim != 2 or values.shape[1] not in (2, 3):
                raise ValueError(
                    f"{name} must have shape (n, 2) or (n, 3); got {values.shape}"
                )
            if values.shape[0] == 0:
                raise ValueError(f"{name} must contain at least one coordinate")
            if values.shape[1] == 2:
                # The plate and aerodynamic surface meshes are planar (x, y).
                # Preserve one row per mesh node when forming 3D moment arms.
                values = np.column_stack((values, np.zeros(values.shape[0])))
            return values

        def as_vectors(values, name):
            values = np.asarray(values, dtype=float)
            if values.ndim != 2 or values.shape[1] != 3:
                raise ValueError(f"{name} must have shape (n, 3); got {values.shape}")
            if values.shape[0] == 0:
                raise ValueError(f"{name} must contain at least one vector")
            return values

        aero_coords = as_xyz(aero_coords, "aero_coords")
        aero_forces = as_vectors(aero_forces, "aero_forces")
        solid_coords = as_xyz(solid_coords, "solid_coords")
        nodal_forces = as_vectors(nodal_forces, "nodal_forces")
        if not all(np.isfinite(values).all() for values in
                   (aero_coords, aero_forces, solid_coords, nodal_forces)):
            raise ValueError("wrench metric coordinates and forces must be finite")
        moment_origin = np.asarray(moment_origin, dtype=float)
        if moment_origin.shape != (3,) or not np.isfinite(moment_origin).all():
            raise ValueError("moment_origin must be a finite three-vector")
        if not np.isfinite(float(epsilon_reg)) or float(epsilon_reg) <= 0.0:
            raise ValueError("epsilon_reg must be finite and positive")
        if aero_coords.shape[0] != aero_forces.shape[0]:
            raise ValueError(
                "Aerodynamic coordinate/force count mismatch: "
                f"{aero_coords.shape[0]} coordinates vs {aero_forces.shape[0]} forces"
            )
        if solid_coords.shape[0] != nodal_forces.shape[0]:
            raise ValueError(
                "Structural coordinate/force count mismatch: "
                f"{solid_coords.shape[0]} coordinates vs {nodal_forces.shape[0]} forces"
            )
        force_fluid = np.sum(aero_forces, axis=0)
        force_solid = np.sum(nodal_forces, axis=0)
        moment_fluid = np.sum(np.cross(aero_coords - moment_origin, aero_forces), axis=0)
        moment_solid = np.sum(np.cross(solid_coords - moment_origin, nodal_forces), axis=0)
        force_residual = force_solid - force_fluid
        moment_residual = moment_solid - moment_fluid
        force_relative_error = float(np.linalg.norm(force_residual)) / max(
            float(np.linalg.norm(force_fluid)), float(epsilon_reg)
        )
        moment_relative_error = float(np.linalg.norm(moment_residual)) / max(
            float(np.linalg.norm(moment_fluid)), float(epsilon_reg)
        )
        return (
            force_fluid,
            force_solid,
            moment_fluid,
            moment_solid,
            force_residual,
            moment_residual,
            force_relative_error,
            moment_relative_error,
        )

    def span_edges_from_stations(self, eta_span_vals):
        return self.crm_backend.span_edges_from_stations(eta_span_vals)

    def panel_polygon_for_span_interval(self, y0, y1):
        return self.crm_backend.panel_polygon_for_span_interval(y0, y1)

    @staticmethod
    def polygon_area(poly):
        return CommonRefinementMesh.polygon_area(poly)

    @staticmethod
    def polygon_centroid(poly):
        return CommonRefinementMesh.polygon_centroid(poly)

    @staticmethod
    def is_inside_halfplane(p, a, b, eps=1.0e-14):
        return CommonRefinementMesh.is_inside_halfplane(p, a, b, eps=eps)

    @staticmethod
    def line_intersection(p1, p2, a, b):
        return CommonRefinementMesh.line_intersection(p1, p2, a, b)

    def clip_polygon_to_convex(self, poly, clip_poly):
        return self.crm_backend.clip_polygon_to_convex(poly, clip_poly)

    @staticmethod
    def barycentric_coords_triangle(p, tri):
        return CommonRefinementMesh.barycentric_coords_triangle(p, tri)

    @staticmethod
    def cg1_triangle_basis(bary):
        return CommonRefinementMesh.cg1_triangle_basis(bary)

    @staticmethod
    def triangle_quadrature_rule():
        return CommonRefinementMesh.triangle_quadrature_rule()

    @staticmethod
    def triangulate_polygon_fan(poly):
        return CommonRefinementMesh.triangulate_polygon_fan(poly)

    def build_common_refinement_operator(self):
        return self.crm_backend.build_common_refinement_operator()

    @staticmethod
    def panel_loads_to_solid_nodal_forces(panel_forces, C, panel_areas):
        return CommonRefinementMesh.panel_loads_to_solid_nodal_forces(panel_forces, C, panel_areas)

    @staticmethod
    def nodal_displacements_to_panel_average(nodal_disp, C, panel_areas):
        return CommonRefinementMesh.nodal_displacements_to_panel_average(nodal_disp, C, panel_areas)

    @staticmethod
    def project_le_te_inextensible(u_le_arr, u_te_arr, le_ref, te_ref):
        Xle = le_ref + u_le_arr
        Xte = te_ref + u_te_arr
        mid = 0.5 * (Xle + Xte)

        ref_vec = te_ref - le_ref
        ref_len = np.linalg.norm(ref_vec, axis=1)

        cur_vec = Xte - Xle
        cur_len = np.linalg.norm(cur_vec, axis=1)
        eps = 1.0e-14

        ref_dir = np.zeros_like(ref_vec)
        ok_ref = ref_len > eps
        ref_dir[ok_ref, :] = ref_vec[ok_ref, :] / ref_len[ok_ref, None]
        if np.any(~ok_ref):
            ref_dir[~ok_ref, :] = np.array([1.0, 0.0, 0.0], dtype=float)

        cur_dir = np.zeros_like(cur_vec)
        ok_cur = cur_len > eps
        cur_dir[ok_cur, :] = cur_vec[ok_cur, :] / cur_len[ok_cur, None]
        if np.any(~ok_cur):
            cur_dir[~ok_cur, :] = ref_dir[~ok_cur, :]

        Xle_p = mid - 0.5 * ref_len[:, None] * cur_dir
        Xte_p = mid + 0.5 * ref_len[:, None] * cur_dir
        u_le_p = Xle_p - le_ref
        u_te_p = Xte_p - te_ref
        return u_le_p, u_te_p, cur_len, ref_len

    @staticmethod
    def project_spanwise_inextensible_line(u_line, ref_line):
        X = ref_line + u_line
        n_pts = X.shape[0]
        if n_pts <= 1:
            return u_line, np.zeros((0,), dtype=float), np.zeros((0,), dtype=float)

        seg_ref_vec = ref_line[1:, :] - ref_line[:-1, :]
        seg_ref_len = np.linalg.norm(seg_ref_vec, axis=1)
        seg_cur_vec = X[1:, :] - X[:-1, :]
        seg_cur_len = np.linalg.norm(seg_cur_vec, axis=1)

        Xp = np.zeros_like(X)
        Xp[0, :] = X[0, :]
        eps = 1.0e-14
        for i in range(1, n_pts):
            v = X[i, :] - X[i - 1, :]
            lv = np.linalg.norm(v)
            if lv > eps:
                d = v / lv
            else:
                rv = ref_line[i, :] - ref_line[i - 1, :]
                lrv = np.linalg.norm(rv)
                if lrv > eps:
                    d = rv / lrv
                else:
                    d = np.array([0.0, 1.0, 0.0], dtype=float)
            Xp[i, :] = Xp[i - 1, :] + seg_ref_len[i - 1] * d

        u_proj = Xp - ref_line
        return u_proj, seg_cur_len, seg_ref_len

    def build_local_rbf_map(self, fluid_points, solid_points, radius, n_neighbors=24):
        """Legacy (pre-F15) Shepard weights; not used by the transfer."""
        return ShepardFilter.build_local_rbf_map(fluid_points, solid_points, radius, n_neighbors=n_neighbors)

    def add_nodal_forces_to_rhs_plate(self, rhs_vec, nodal_forces, *_legacy_dof_args):
        """Add nodal forces on the declared load trace (n_trace x 3) to the global load vector.

        crm / rbf: the CG1 interface vertices; line_mccrm and rbf with
        rbf_source_space=p2_trace: the P2 trace DOFs (vertices and edge midpoints). DOFs are coordinate-matched (F9); the
        legacy node-id and per-component dofmap arguments are accepted and ignored.
        """
        nodal_forces = np.asarray(nodal_forces, dtype=float).reshape(-1, 3)
        if nodal_forces.shape[0] != len(self.load_trace_dofs[0]):
            raise ValueError(f"{nodal_forces.shape[0]} nodal forces for a load trace of "
                             f"{len(self.load_trace_dofs[0])} points ({self.force_transfer_mode})")
        arr = rhs_vec.get_local()
        for k in range(3):
            np.add.at(arr, self.load_trace_dofs[k], nodal_forces[:, k])
        rhs_vec.set_local(arr)
        rhs_vec.apply("insert")

    def get_load_trace_displacements(self, q_fun):
        """(u_x, u_y, w) at the points of the declared load trace."""
        q_arr = q_fun.vector().get_local()
        return np.column_stack([q_arr[self.load_trace_dofs[k]] for k in range(3)])

    def get_nodal_displacements_plate(self, q_fun, *_legacy_dof_args):
        """(u_x, u_y, w) at the interface nodes via the coordinate-matched DOFs (F9)."""
        q_arr = q_fun.vector().get_local()
        out = np.zeros((len(self.interface_dofs[0]), 3), dtype=float)
        for k in range(3):
            out[:, k] = q_arr[self.interface_dofs[k]]
        return out


__all__ = ["CouplingTransfer"]

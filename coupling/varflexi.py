import argparse
import csv
import errno
import json
import math
import os
import socket
from time import perf_counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml


def load_yaml_config(config_dir, *candidate_names):
    for name in candidate_names:
        cfg_path = os.path.join(config_dir, name)
        if os.path.exists(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as stream:
                return yaml.safe_load(stream)
    raise FileNotFoundError(
        f"could not find this config file in {config_dir}: {', '.join(candidate_names)}"
    )

def cfg_get(cfg, *keys, default=None):
    cur = cfg
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def as_bool(value, default=False):
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in ("0", "false", "no", "off", "")


def vector_rows(raw: Any, key: str) -> List[List[float]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise RuntimeError(f"Payload key '{key}' must be a list")

    rows: List[List[float]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            raise RuntimeError(f"Payload key '{key}' entry {idx} is not a 3-vector")
        rows.append([float(item[0]), float(item[1]), float(item[2])])
    return rows


def vector_norm(rows: Sequence[Sequence[float]]) -> float:
    total = 0.0
    for row in rows:
        for value in row[:3]:
            total += float(value) ** 2
    return total ** 0.5


def residual_metrics(
    current: Sequence[Sequence[float]],
    previous: Optional[Sequence[Sequence[float]]],
    epsilon_reg: float,
) -> Tuple[float, float, float]:
    reference_norm = vector_norm(current)
    if previous is None or len(current) == 0 or len(current) != len(previous):
        return float("nan"), reference_norm, float("nan")

    residual_sq = 0.0
    for a, b in zip(current, previous):
        dx = float(a[0]) - float(b[0])
        dy = float(a[1]) - float(b[1])
        dz = float(a[2]) - float(b[2])
        residual_sq += dx * dx + dy * dy + dz * dz

    residual = residual_sq ** 0.5
    relative_error = residual / max(reference_norm + epsilon_reg, 1.0e-300)
    return residual, reference_norm, relative_error


def transfer_metrics(
    structural_common: Sequence[Sequence[float]],
    fluid_common: Sequence[Sequence[float]],
    epsilon_reg: float,
) -> Tuple[float, float]:
    if len(structural_common) == 0 or len(structural_common) != len(fluid_common):
        return float("nan"), float("nan")

    residual_sq = 0.0
    reference_sq = 0.0
    for structural_row, fluid_row in zip(structural_common, fluid_common):
        for structural_value, fluid_value in zip(structural_row[:3], fluid_row[:3]):
            structural_value = float(structural_value)
            fluid_value = float(fluid_value)
            diff = structural_value - fluid_value
            residual_sq += diff * diff
            reference_sq += fluid_value * fluid_value

    residual = residual_sq ** 0.5
    reference_norm = reference_sq ** 0.5
    relative_error = residual / max(reference_norm + epsilon_reg, 1.0e-300)
    return residual, relative_error


def _direction(raw: Any, key: str) -> List[float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise RuntimeError(f"fluid payload must carry '{key}' as a 3-vector (wind axes, audit F3)")
    return [float(v) for v in raw]


def force_components(
    forces: Sequence[Sequence[float]],
    lift_dir: Sequence[float],
    drag_dir: Sequence[float],
) -> Tuple[float, float]:
    """Lift and drag in wind axes: projections on the lift/drag unit vectors."""
    lift = 0.0
    drag = 0.0
    for row in forces:
        lift += sum(float(row[k]) * float(lift_dir[k]) for k in range(3))
        drag += sum(float(row[k]) * float(drag_dir[k]) for k in range(3))
    return lift, drag


def force_coefficients(
    forces: Sequence[Sequence[float]],
    q_inf: Optional[float],
    ref_area: Optional[float],
    lift_dir: Sequence[float],
    drag_dir: Sequence[float],
) -> Tuple[float, float]:
    lift, drag = force_components(forces, lift_dir, drag_dir)
    if q_inf is None or ref_area is None:
        return float("nan"), float("nan")
    denom = max(float(q_inf) * float(ref_area), 1.0e-16)
    return lift / denom, drag / denom


def optional_float(data: Dict[str, Any], key: str, default: float = float("nan")) -> float:
    value = data.get(key, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


@dataclass
class CouplingRuntimeState:
    prev_geometry: Optional[List[List[float]]] = None
    prev_forces: Optional[List[List[float]]] = None
    prev_forces_unsteady: Optional[List[List[float]]] = None
    # Interface energy bookkeeping (audit F14).
    prev_force_points: Optional[List[List[float]]] = None
    prev_unsteady_points: Optional[List[List[float]]] = None
    prev_force_sent: Optional[List[List[float]]] = None
    prev_force_unsteady_sent: Optional[List[List[float]]] = None
    prev_force_raw: Optional[List[List[float]]] = None
    prev_force_unsteady_raw: Optional[List[List[float]]] = None
    prev_fluid_time: float = float("nan")
    pending_work_solid: float = float("nan")
    pending_work_solid_applied: float = float("nan")
    cum_work_fluid: float = 0.0
    cum_work_solid: float = 0.0
    cum_gross_work: float = 0.0


class VarFlExICoupler:
    def __init__(self, config_path: str):
        self.repo_root = os.path.abspath(os.path.dirname(__file__))
        self.config_path = config_path
        self.coupling_params = load_yaml_config(config_path, "coupling_params.yaml")

        self.host=str(cfg_get(self.coupling_params, "host", default="127.0.0.1"))
        self.port=int(cfg_get(self.coupling_params, "port", default=9000))
        self.total_time = float(cfg_get(self.coupling_params, "total_time", default=0.0))
        self.nsteps=int(cfg_get(self.coupling_params,"n_steps",default=cfg_get(self.coupling_params, "nsteps", default=1000)))
        self.dt = self.total_time / self.nsteps if self.total_time > 0.0 and self.nsteps > 0 else float("nan")
        self.force_relax = float(cfg_get(self.coupling_params, "force_relax", default=1.0))
        self.geom_relax = float(cfg_get(self.coupling_params, "geom_relax", default=1.0))
        self.force_change_warning_relative = float(
            cfg_get(self.coupling_params, "force_change_warning_relative", default=0.5)
        )
        self.force_change_warning_interval = max(
            1, int(cfg_get(self.coupling_params, "force_change_warning_interval", default=20))
        )
        self._last_force_change_warning_step = 0
        self.epsilon_reg = float(cfg_get(self.coupling_params, "epsilon_reg", default=1.0e-16))
        # The former "Aitken" option was an amplitude-dependent heuristic filter
        # (x0.9 / x1.05 of the relaxation factor), not Aitken's method, and this
        # coupler performs no sub-iterations for it to accelerate (audit F44).
        if as_bool(cfg_get(self.coupling_params, "use_aitken", default=False)):
            raise ValueError("use_aitken is not supported: the coupling is a single pass per step "
                             "(no sub-iterations); the old option was a heuristic load filter")
        if not 0.0 < self.force_relax <= 1.0:
            raise ValueError("force_relax must lie in (0, 1]")
        self.debug_io = as_bool(cfg_get(self.coupling_params, "debug_io", default=False))
        # Opt-in 4th MC-CRM constraint (zero mixed moment, studies/work_conservation/
        # THEORY.md). The solid builds the operator; the coupler checks at step 1
        # that the solid really applied it instead of silently ignoring the key.
        self.crm_mixed_moment_constraint = as_bool(
            cfg_get(self.coupling_params, "crm_mixed_moment_constraint", default=False))

        results_root = cfg_get(self.coupling_params, "results_root", default=os.path.join(self.repo_root, "results"))
        if os.path.isabs(results_root):
            base_results_root = results_root
        else:
            base_results_root = os.path.abspath(os.path.join(self.repo_root, "..", results_root))
        self.results_dir = os.path.join(base_results_root, "coupling")
        os.makedirs(self.results_dir, exist_ok=True)
        self.log_csv_path = os.path.join(self.results_dir, "coupling_history.csv")
        self.history_jsonl_path = os.path.join(self.results_dir, "forces_sent_received_history.jsonl")
        self.metadata_json_path = os.path.join(self.results_dir, "coupling_run_metadata.json")

        self.energy_csv_path = os.path.join(self.results_dir, "interface_energy_history.csv")
        self.state = CouplingRuntimeState()

    def port_owner_hint(self) -> str:
        return f"Port {self.port} is already in use. Stop the old process or choose another port."

    def read_json_line(self, stream, name):
        line = stream.readline()
        if line == "":
            raise RuntimeError(f"{name} disconnected or sent empty line")
        return json.loads(line)

    def accept_role(self, server, fluid_conn, fluid_file, solid_conn, solid_file):
        conn, addr = server.accept()
        stream = conn.makefile("r", encoding="utf-8")
        hello = self.read_json_line(stream, f"Client@{addr}")
        role = str(hello.get("role", "")).strip().lower()

        if role == "fluid":
            if fluid_conn is not None:
                raise RuntimeError("Duplicate fluid connection")
            print(f"Fluid connected from {addr}.")
            return conn, stream, solid_conn, solid_file
        if role == "solid":
            if solid_conn is not None:
                raise RuntimeError("Duplicate solid connection")
            print(f"Solid connected from {addr}.")
            return fluid_conn, fluid_file, conn, stream

        raise RuntimeError(f"Client {addr} must send role handshake {{\"role\":\"fluid\"|\"solid\"}}")

    def bind_server(self):
        print("Starting coupling server...")
        print(
            "Coupling config: "
            f"NSTEPS={self.nsteps}, FORCE_RELAX={self.force_relax}, "
            f"GEOM_RELAX={self.geom_relax}"
        )

        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            server.bind((self.host, self.port))
        except OSError as err:
            if err.errno == errno.EADDRINUSE:
                raise RuntimeError(
                    f"Port {self.port} is already in use on {self.host}.\n"
                    f"{self.port_owner_hint()}\n"
                    f"Stop the old process or run with another port."
                ) from err
            raise
        server.listen(2)
        return server

    def wait_for_clients(self, server):
        fluid_conn, fluid_file = None, None
        solid_conn, solid_file = None, None
        print("Waiting for fluid and solid role handshakes...")
        while fluid_conn is None or solid_conn is None:
            fluid_conn, fluid_file, solid_conn, solid_file = self.accept_role(
                server, fluid_conn, fluid_file, solid_conn, solid_file
            )
        print("Both participants connected.")
        return fluid_conn, fluid_file, solid_conn, solid_file

    def validate_geometry_payload(self, geo_data: Dict[str, Any], geometry: List[List[float]], step: int):
        if not isinstance(geometry, list) or len(geometry) == 0:
            raise RuntimeError(f"Solid sent invalid geometry payload at step {step}")

        n_span = int(geo_data.get("n_span", 0)) if "n_span" in geo_data else 0
        n_chord = int(geo_data.get("n_chord", 0)) if "n_chord" in geo_data else 0
        if n_span > 0 and n_chord > 0:
            expected = n_span * n_chord
            if len(geometry) != expected:
                raise RuntimeError(
                    f"Solid geometry length mismatch at step {step}: "
                    f"received {len(geometry)}, expected {expected} ({n_span}x{n_chord})"
                )

            rot = geo_data.get("rotation", [])
            if isinstance(rot, list) and len(rot) not in (0, expected):
                raise RuntimeError(
                    f"Solid rotation length mismatch at step {step}: "
                    f"received {len(rot)}, expected {expected} ({n_span}x{n_chord})"
                )

            idxing = str(geo_data.get("indexing", "span-major"))
            if idxing not in ("span-major", "chord-major"):
                raise RuntimeError(f"Unsupported indexing '{idxing}' at step {step}")

    def validate_force_payload(self, force_data: Dict[str, Any], forces: List[List[float]], step: int):
        if not isinstance(forces, list):
            raise RuntimeError(f"Fluid sent invalid force payload at step {step}")
        if len(forces) == 0:
            raise RuntimeError(f"Fluid sent empty force payload at step {step}")

        n_span = int(force_data.get("n_span", 0)) if "n_span" in force_data else 0
        n_chord = int(force_data.get("n_chord", 0)) if "n_chord" in force_data else 0
        if n_span > 0 and n_chord > 0:
            expected = n_span * n_chord
            if len(forces) != expected:
                raise RuntimeError(
                    f"Fluid force length mismatch at step {step}: "
                    f"received {len(forces)}, expected {expected} ({n_span}x{n_chord})"
                )

    def relax_forces(self, forces: List[List[float]], forces_unsteady: Optional[List[List[float]]] = None):
        """Under-relax the panel forces (the only relaxation in the chain, F43).

        A relaxation factor w < 1 is a first-order low-pass filter on the load:
        lag atan[(1-w) sin(wdt) / (1-(1-w) cos(wdt))] and gain loss, i.e.
        artificial damping of the coupled response. The default is 1 (off).
        """
        force_inc, force_reference_norm, force_rel_inc = residual_metrics(
            forces, self.state.prev_forces, self.epsilon_reg
        )
        w = self.force_relax

        def blend(new, old):
            if old is None or w >= 1.0:
                return [row[:] for row in new]
            return [[w * float(a) + (1.0 - w) * float(b) for a, b in zip(rn, ro)]
                    for rn, ro in zip(new, old)]

        relaxed = blend(forces, self.state.prev_forces)
        relaxed_uns = None
        if forces_unsteady is not None:
            old_uns = self.state.prev_forces_unsteady
            if old_uns is None and self.state.prev_forces is not None:
                old_uns = [[0.0, 0.0, 0.0] for _ in forces_unsteady]   # previous unsteady part was zero
            relaxed_uns = blend(forces_unsteady, old_uns)
            self.state.prev_forces_unsteady = [row[:] for row in relaxed_uns]
        elif self.state.prev_forces_unsteady is not None:
            relaxed_uns = blend([[0.0, 0.0, 0.0] for _ in forces], self.state.prev_forces_unsteady)
            self.state.prev_forces_unsteady = [row[:] for row in relaxed_uns]
        self.state.prev_forces = [row[:] for row in relaxed]
        return relaxed, relaxed_uns, w, force_inc, force_reference_norm, force_rel_inc

    def interface_energy_row(self, force_data: Dict[str, Any], step: int):
        """Close the interval [t_(k-1), t_k] of the interface energy balance.

        Fluid side: the force the solid received in row k-1 times the motion of
        the fluid's force-application points between callback k-1 and k (the
        fluid geometry at callback k is the structural state after solid step
        k-1). Solid side: f_nodal . dq of the same solid step. Their difference
        is the interface energy defect of the transfer (geometry and load
        operators, eta locations, time levels). Returns None for the first row.
        """
        pts = vector_rows(force_data.get("force_application_point_absolute"), "force_application_point_absolute")
        upts = vector_rows(force_data.get("unsteady_force_point_absolute"), "unsteady_force_point_absolute")
        st = self.state
        row = None
        if st.prev_force_points is not None and pts and len(pts) == len(st.prev_force_points):
            def work(F, X1, X0):
                return sum(sum(float(f[k]) * (float(a[k]) - float(b[k])) for k in range(3))
                           for f, a, b in zip(F, X1, X0))

            def gross(F, X1, X0):
                return sum(math.sqrt(sum(float(f[k]) ** 2 for k in range(3))) *
                           math.sqrt(sum((float(a[k]) - float(b[k])) ** 2 for k in range(3)))
                           for f, a, b in zip(F, X1, X0))

            F_sent = st.prev_force_sent
            F_uns = st.prev_force_unsteady_sent
            if F_uns is not None and upts and st.prev_unsteady_points is not None:
                F_main = [[a - b for a, b in zip(r, u)] for r, u in zip(F_sent, F_uns)]
                wf = work(F_main, pts, st.prev_force_points) + work(F_uns, upts, st.prev_unsteady_points)
                g = gross(F_main, pts, st.prev_force_points) + gross(F_uns, upts, st.prev_unsteady_points)
            else:
                wf = work(F_sent, pts, st.prev_force_points)
                g = gross(F_sent, pts, st.prev_force_points)
            F_raw, F_uns_raw = st.prev_force_raw, st.prev_force_unsteady_raw
            if F_uns_raw is not None and upts and st.prev_unsteady_points is not None:
                F_main_raw = [[a - b for a, b in zip(r, u)] for r, u in zip(F_raw, F_uns_raw)]
                wf_raw = work(F_main_raw, pts, st.prev_force_points) + work(F_uns_raw, upts, st.prev_unsteady_points)
            else:
                wf_raw = work(F_raw, pts, st.prev_force_points)
            ws = st.pending_work_solid
            big = max(abs(wf), abs(ws)) if math.isfinite(ws) else float("nan")
            if math.isfinite(ws):
                st.cum_work_fluid += wf
                st.cum_work_solid += ws
                st.cum_gross_work += g
            row = {
                "interval": step - 1,
                "t_start_s": st.prev_fluid_time,
                "t_end_s": optional_float(force_data, "fluid_time_s"),
                "work_fluid_J": wf,
                "work_fluid_unrelaxed_force_J": wf_raw,
                "work_solid_J": ws,
                "work_defect_J": wf - ws,
                # Per-interval relative defect, two normalisations (studies/work_conservation):
                # |D| / max(|W_f|, |W_s|) (paper e_W) and |D| / sum |F_a||dX_a| (gross).
                "relative_defect": abs(wf - ws) / big if big and big > 1e-300 else float("nan"),
                "relative_defect_gross": abs(wf - ws) / g if g > 1e-300 else float("nan"),
                # Work of the load the solid actually integrated (generalized-alpha
                # stage extrapolation, F8) over the same dq; its difference from
                # work_solid_J is a time-integration term, not a transfer defect.
                "work_solid_applied_load_J": st.pending_work_solid_applied,
                "gross_work_J": g,
                "cum_work_fluid_J": st.cum_work_fluid,
                "cum_work_solid_J": st.cum_work_solid,
                "cum_defect_J": st.cum_work_fluid - st.cum_work_solid,
                "cum_gross_work_J": st.cum_gross_work,
                "cum_relative_defect": (st.cum_work_fluid - st.cum_work_solid) / max(st.cum_gross_work, 1e-300),
            }
        st.prev_force_points = pts or None
        st.prev_unsteady_points = upts or None
        st.prev_fluid_time = optional_float(force_data, "fluid_time_s")
        return row

    @staticmethod
    def _json_safe(value):
        """Replace non-finite floats by None: JSON has no NaN/Inf and the Julia
        parser rejects them (undefined increments are NaN by design, F40)."""
        if isinstance(value, float):
            return value if math.isfinite(value) else None
        if isinstance(value, dict):
            return {k: VarFlExICoupler._json_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [VarFlExICoupler._json_safe(v) for v in value]
        return value

    def send_json(self, conn, payload: Dict[str, Any]):
        conn.sendall((json.dumps(self._json_safe(payload), allow_nan=False) + "\n").encode("utf-8"))

    CSV_COLUMNS = [
        "step", "fluid_time_s", "solid_interval_end_s", "force_relax_used",
        "force_relative_increment",
        "interface_work_fluid_J", "interface_work_solid_J", "interface_work_defect_J",
        "cum_interface_relative_defect",
        "force_transfer_residual_norm", "force_transfer_relative_error",
        "moment_transfer_residual_norm", "moment_transfer_relative_error",
        "moment_residual_x_Nm", "moment_residual_y_Nm", "moment_residual_z_Nm", "pitching_moment_relative_error",
        "geometry_transfer_relative_error",
        "force_transfer_apply_time", "geometry_transfer_apply_time", "solid_solve_time", "solid_io_time",
        "cp_geometry_rms_error", "cp_geometry_max_error", "cp_geometry_relative_rms_error",
        "cp_geometry_reference_rms", "cp_chord_representation_rms_error", "cp_geometry_mapping_rms_error",
        "lift", "drag", "cl", "cd", "cm", "lift_sent", "drag_sent", "normal_force", "axial_force",
        "solid_step_time", "fluid_step_time", "fluid_advance_between_callbacks_time", "coupler_step_wall_time",
        "particle_count", "bound_circulation_l2_norm",
        "newton_iterations", "newton_residual_norm", "newton_relative_residual", "newton_load_stages",
        "wait_for_solid_geometry_time", "server_send_geometry_time", "wait_for_fluid_force_time",
        "server_force_processing_time", "server_send_force_time", "wait_for_solid_diagnostic_time",
    ]
    ENERGY_COLUMNS = [
        "interval", "t_start_s", "t_end_s", "work_fluid_J", "work_fluid_unrelaxed_force_J", "work_solid_J",
        "work_defect_J", "relative_defect", "relative_defect_gross", "work_solid_applied_load_J",
        "gross_work_J", "cum_work_fluid_J", "cum_work_solid_J", "cum_defect_J",
        "cum_gross_work_J", "cum_relative_defect",
    ]

    @staticmethod
    def _fmt(value):
        if value is None:
            return ""
        if isinstance(value, (int,)) and not isinstance(value, bool):
            return str(value)
        try:
            v = float(value)
        except (TypeError, ValueError):
            return str(value)
        return f"{v:.6e}" if math.isfinite(v) else "nan"

    def run(self):
        server = self.bind_server()
        log_fp = open(self.log_csv_path, "w", newline="", encoding="utf-8")
        history_fp = open(self.history_jsonl_path, "w", encoding="utf-8")
        energy_fp = open(self.energy_csv_path, "w", newline="", encoding="utf-8")
        fluid_conn = fluid_file = solid_conn = solid_file = None

        try:
            writer = csv.DictWriter(log_fp, fieldnames=self.CSV_COLUMNS)
            writer.writeheader()
            energy_writer = csv.DictWriter(energy_fp, fieldnames=self.ENERGY_COLUMNS)
            energy_writer.writeheader()

            fluid_conn, fluid_file, solid_conn, solid_file = self.wait_for_clients(server)

            for step in range(1, self.nsteps + 1):
                step_wall_start = perf_counter()
                print(f"\n--- Step {step} ---")
                timing_start = perf_counter()
                geo_data = self.read_json_line(solid_file, "Solid")
                wait_for_solid_geometry_time = perf_counter() - timing_start
                geometry = vector_rows(geo_data.get("geometry", []), "geometry")
                self.validate_geometry_payload(geo_data, geometry, step)

                geometry_inc, geometry_reference_norm, geometry_rel_inc = residual_metrics(
                    geometry, self.state.prev_geometry, self.epsilon_reg)
                self.state.prev_geometry = [row[:] for row in geometry]
                if self.debug_io and geometry:
                    geom_mag = [(g[0] ** 2 + g[1] ** 2 + g[2] ** 2) ** 0.5 for g in geometry]
                    print(f"Geometry max={max(geom_mag):.6e}, mean={sum(geom_mag)/len(geom_mag):.6e}")

                timing_start = perf_counter()
                self.send_json(fluid_conn, geo_data)
                server_send_geometry_time = perf_counter() - timing_start

                timing_start = perf_counter()
                force_data = self.read_json_line(fluid_file, "Fluid")
                wait_for_fluid_force_time = perf_counter() - timing_start
                force_processing_start = perf_counter()
                forces = vector_rows(force_data.get("force", []), "force")
                self.validate_force_payload(force_data, forces, step)
                forces_uns = vector_rows(force_data.get("force_unsteady"), "force_unsteady") or None
                if forces_uns is not None and not any(any(v != 0.0 for v in r) for r in forces_uns):
                    forces_uns = None
                lift_dir = _direction(force_data.get("lift_direction"), "lift_direction")
                drag_dir = _direction(force_data.get("drag_direction"), "drag_direction")
                bound_circulation = force_data.get("bound_circulation")
                if bound_circulation is not None:
                    if not isinstance(bound_circulation, list) or len(bound_circulation) != len(forces):
                        raise RuntimeError(f"Bound-circulation payload length mismatch at step {step}")
                    bound_circulation = [float(value) for value in bound_circulation]
                    if not all(math.isfinite(value) for value in bound_circulation):
                        raise RuntimeError(f"Non-finite bound circulation at step {step}")
                particle_count = force_data.get("particle_count")
                if particle_count is not None:
                    particle_count = int(particle_count)
                    if particle_count < 0:
                        raise RuntimeError(f"Negative particle count at step {step}")

                # Interface energy: close the previous interval with the new
                # force-application points before the state is overwritten.
                energy_row = self.interface_energy_row(force_data, step)
                if energy_row is not None:
                    energy_writer.writerow({k: self._fmt(energy_row.get(k)) for k in self.ENERGY_COLUMNS})
                    energy_fp.flush()

                forces_received_raw = [row[:] for row in forces]
                relaxed_forces, relaxed_uns, relax_used, force_inc, force_reference_norm, force_rel_inc = \
                    self.relax_forces(forces, forces_uns)
                if (
                    math.isfinite(force_rel_inc)
                    and force_rel_inc >= self.force_change_warning_relative
                    and step - self._last_force_change_warning_step >= self.force_change_warning_interval
                ):
                    print(
                        f"WARNING: force change is large at step {step}: "
                        f"relative increment={force_rel_inc:.3e} "
                        f"(warning threshold={self.force_change_warning_relative:.3e}); "
                        "check fluid loads, structural response, and coupling stability"
                    )
                    self._last_force_change_warning_step = step
                self.state.prev_force_sent = [row[:] for row in relaxed_forces]
                self.state.prev_force_unsteady_sent = relaxed_uns
                self.state.prev_force_raw = forces_received_raw
                self.state.prev_force_unsteady_raw = [r[:] for r in forces_uns] if forces_uns is not None else None

                q_inf = force_data.get("q_inf")
                ref_area = force_data.get("ref_area")
                # The fluid's lift/drag/cl/cd (raw, wind axes) are kept; the
                # load actually sent to the solid is reported separately (F43).
                lift_sent, drag_sent = force_components(relaxed_forces, lift_dir, drag_dir)
                fluid_step_time = optional_float(force_data, "fluid_step_time")
                fluid_advance_between_callbacks_time = optional_float(
                    force_data, "fluid_advance_between_callbacks_time",
                    default=optional_float(force_data, "fluid_interstep_time"),
                )
                force_data["force"] = relaxed_forces
                if relaxed_uns is not None:
                    force_data["force_unsteady"] = relaxed_uns
                force_data["force_increment"] = force_inc
                force_data["force_reference_norm"] = force_reference_norm
                force_data["force_relative_increment"] = force_rel_inc

                solid_geometry_absolute = (
                    vector_rows(geo_data.get("geometry_le_absolute", []), "geometry_le_absolute")
                    + vector_rows(geo_data.get("geometry_te_absolute", []), "geometry_te_absolute")
                )
                fluid_geometry_absolute = (
                    vector_rows(force_data.get("geometry_le_absolute", []), "geometry_le_absolute")
                    + vector_rows(force_data.get("geometry_te_absolute", []), "geometry_te_absolute")
                )
                geometry_transfer_residual, geometry_transfer_relative_error = transfer_metrics(
                    solid_geometry_absolute, fluid_geometry_absolute, self.epsilon_reg)

                server_force_processing_time = perf_counter() - force_processing_start
                timing_start = perf_counter()
                self.send_json(solid_conn, force_data)
                server_send_force_time = perf_counter() - timing_start
                timing_start = perf_counter()
                diag = self.read_json_line(solid_file, "Solid force-transfer diagnostic")
                wait_for_solid_diagnostic_time = perf_counter() - timing_start
                if diag.get("type") != "force_transfer_diagnostics":
                    raise RuntimeError(
                        "Solid sent an unexpected message while coupling expected "
                        f"force-transfer diagnostics at step {step}: {diag}"
                    )
                if int(diag.get("step", -1)) != step:
                    raise RuntimeError(
                        f"Solid force-transfer diagnostic step mismatch: got {diag.get('step')}, expected {step}")
                self.state.pending_work_solid = optional_float(diag, "interface_work_solid")
                self.state.pending_work_solid_applied = optional_float(diag, "interface_work_solid_applied_load")

                if step == 1:
                    solid_mixed = diag.get("crm_mixed_moment_constraint")
                    if self.crm_mixed_moment_constraint and solid_mixed is not True:
                        raise RuntimeError(
                            "coupling_params crm_mixed_moment_constraint=true but the solid reports "
                            f"crm_mixed_moment_constraint={solid_mixed!r}: the solid must pass the key to "
                            "CouplingTransfer and report it in its force-transfer diagnostic")
                    run_metadata = {
                        key: diag.get(key) for key in (
                            "force_transfer_mode", "displacement_transfer_mode", "crm_moment_conservative",
                            "crm_minimum_active_force_weight", "crm_max_moment_constraint_residual",
                            "rbf_radius", "rbf_neighbors", "rbf_source_space", "eta_force", "load_time_level",
                            "operator_adjointness_relative_error", "n_structural_dof",
                            "crm_mixed_moment_constraint", "crm_mixed_moment_fallback_panels", "line_transfer_stats",
                            "rotation_model", "rotary_inertia",
                            "crm_max_abs_mixed_second_moment_m2")
                    }
                    run_metadata.update({
                        "crm_force_operator_setup_time_s": diag.get("crm_setup_time"),
                        "rbf_force_operator_setup_time_s": diag.get("rbf_setup_time"),
                        "rbf_geometry_operator_setup_time_s": diag.get("geometry_rbf_setup_time"),
                        "crm_geometry_operator_setup_time_s": diag.get("geometry_crm_setup_time"),
                        "force_relax": self.force_relax,
                        "unsteady_force_model": force_data.get("unsteady_force_model"),
                        "lift_direction": lift_dir,
                        "drag_direction": drag_dir,
                        "time_convention": "row k: fluid force at fluid_time_s=(k-1)dt on the geometry of "
                                           "solid step k-1; solid step k integrates [t_(k-1), t_k], "
                                           "solid_interval_end_s=k dt",
                    })
                    with open(self.metadata_json_path, "w", encoding="utf-8") as metadata_fp:
                        json.dump(run_metadata, metadata_fp, indent=2, allow_nan=True)
                    print(f"Transfer configuration: {run_metadata}")

                fluid_time = optional_float(force_data, "fluid_time_s")
                row = {
                    "step": step,
                    "fluid_time_s": fluid_time,
                    "solid_interval_end_s": optional_float(diag, "solid_time_end_s",
                                                           default=step * self.dt if self.dt == self.dt else float("nan")),
                    "force_relax_used": relax_used,
                    "force_relative_increment": force_rel_inc,
                    "interface_work_fluid_J": energy_row["work_fluid_J"] if energy_row else float("nan"),
                    "interface_work_solid_J": energy_row["work_solid_J"] if energy_row else float("nan"),
                    "interface_work_defect_J": energy_row["work_defect_J"] if energy_row else float("nan"),
                    "cum_interface_relative_defect": energy_row["cum_relative_defect"] if energy_row else float("nan"),
                    "geometry_transfer_relative_error": geometry_transfer_relative_error,
                    "lift": optional_float(force_data, "lift"),
                    "drag": optional_float(force_data, "drag"),
                    "cl": optional_float(force_data, "cl"),
                    "cd": optional_float(force_data, "cd"),
                    "cm": optional_float(force_data, "cm"),
                    "lift_sent": lift_sent,
                    "drag_sent": drag_sent,
                    "normal_force": optional_float(force_data, "normal_force"),
                    "axial_force": optional_float(force_data, "axial_force"),
                    "fluid_step_time": fluid_step_time,
                    "fluid_advance_between_callbacks_time": fluid_advance_between_callbacks_time,
                    "particle_count": particle_count,
                    "bound_circulation_l2_norm": math.sqrt(sum(v * v for v in bound_circulation or [])),
                    "wait_for_solid_geometry_time": wait_for_solid_geometry_time,
                    "server_send_geometry_time": server_send_geometry_time,
                    "wait_for_fluid_force_time": wait_for_fluid_force_time,
                    "server_force_processing_time": server_force_processing_time,
                    "server_send_force_time": server_send_force_time,
                    "wait_for_solid_diagnostic_time": wait_for_solid_diagnostic_time,
                }
                # Solid step-k quantities come from the step-k diagnostic (F12).
                for key in ("force_transfer_residual_norm", "force_transfer_relative_error",
                            "moment_transfer_residual_norm", "moment_transfer_relative_error",
                            "force_transfer_apply_time", "geometry_transfer_apply_time", "solid_solve_time",
                            "solid_io_time", "cp_geometry_rms_error", "cp_geometry_max_error",
                            "cp_geometry_relative_rms_error", "cp_geometry_reference_rms",
                            "cp_chord_representation_rms_error", "cp_geometry_mapping_rms_error",
                            "solid_step_time", "newton_iterations", "newton_residual_norm",
                            "newton_relative_residual", "newton_load_stages"):
                    row[key] = optional_float(diag, key)
                # F46: components instead of one origin-dependent norm.
                vec = diag.get("moment_transfer_residual_vector") or [None, None, None]
                for comp, value in zip(("x", "y", "z"), vec):
                    row[f"moment_residual_{comp}_Nm"] = value
                row["pitching_moment_relative_error"] = optional_float(diag, "pitching_moment_relative_error")
                row["coupler_step_wall_time"] = perf_counter() - step_wall_start

                history = dict(row)
                history.update({
                    "solid_time_s_of_geometry": optional_float(geo_data, "solid_time_s"),
                    "geometry_increment": geometry_inc,
                    "geometry_relative_increment": geometry_rel_inc,
                    "geometry_transfer_residual": geometry_transfer_residual,
                    "n_span": force_data.get("n_span"),
                    "n_chord": force_data.get("n_chord"),
                    "indexing": force_data.get("indexing", "span-major"),
                    "bound_circulation": bound_circulation,
                    "rVPM_RK3_stage_times_s": force_data.get("rVPM_RK3_stage_times_s", []),
                    "rVPM_RK3_stage_source_norms": force_data.get("rVPM_RK3_stage_source_norms", []),
                    "force_received": forces_received_raw,
                    "force_sent": relaxed_forces,
                    "force_unsteady_sent": relaxed_uns,
                    "lift_direction": lift_dir,
                    "drag_direction": drag_dir,
                    "force_application_point_absolute": force_data.get("force_application_point_absolute"),
                    "interface_work_solid_applied_load_J": optional_float(diag, "interface_work_solid_applied_load"),
                })
                json.dump(history, history_fp, allow_nan=True)
                history_fp.write("\n")
                history_fp.flush()
                writer.writerow({k: self._fmt(row.get(k)) for k in self.CSV_COLUMNS})
                log_fp.flush()

            print("Coupling finished.")
            print(f"Coupling diagnostics saved at: {self.log_csv_path}")
            print(f"Force transfer history saved at: {self.history_jsonl_path}")
            print(f"Interface energy history saved at: {self.energy_csv_path}")
        finally:
            try:
                if fluid_file is not None:
                    fluid_file.close()
            finally:
                try:
                    if solid_file is not None:
                        solid_file.close()
                finally:
                    try:
                        if fluid_conn is not None:
                            fluid_conn.close()
                    finally:
                        try:
                            if solid_conn is not None:
                                solid_conn.close()
                        finally:
                            server.close()
                            log_fp.close()
                            history_fp.close()
                            energy_fp.close()


def main():
    parser=argparse.ArgumentParser(description="coupling server params path")
    default_config_path=os.path.join(os.path.abspath(os.path.dirname(__file__)), "config")
    parser.add_argument("--config_path", type=str, default=default_config_path)
    args=parser.parse_args()

    coupler=VarFlExICoupler(args.config_path)
    coupler.run()


if __name__ == "__main__":
    main()

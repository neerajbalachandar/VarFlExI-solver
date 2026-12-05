import os
import sys
from time import perf_counter

print("cwd =", os.getcwd())
print("sys.path =")
for p in sys.path:
    print(" ", p)

from dolfin import *
import argparse
import csv
import json
import math
import os
import socket

import numpy as np
import yaml
from pathlib import Path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils import SolidDomain, ReissnerMindlinModel
from coupling.utils.coupling_transfer import CouplingTransfer

parameters["form_compiler"]["cpp_optimize"] = True
parameters["form_compiler"]["optimize"] = True


def load_yaml_config(config_dir, *candidate_names):
    for name in candidate_names:
        cfg_path = os.path.join(config_dir, name)
        if os.path.exists(cfg_path):
            with open(cfg_path, "r") as stream:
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


def optional_float(data, key, default=np.nan):
    try:
        value = data.get(key, default)
        return float(value)
    except (TypeError, ValueError):
        return default


def vector_norm(rows):
    arr = np.asarray(rows, dtype=float)
    if arr.size == 0:
        return 0.0
    return float(np.linalg.norm(arr.reshape(-1)))


def residual_metrics(current, previous, epsilon_reg):
    reference_norm = vector_norm(current)
    # No previous value: the increment is undefined (NaN), not zero (audit F40).
    if previous is None:
        return float("nan"), reference_norm, float("nan")
    current_arr = np.asarray(current, dtype=float)
    previous_arr = np.asarray(previous, dtype=float)
    if current_arr.shape != previous_arr.shape or current_arr.size == 0:
        return float("nan"), reference_norm, float("nan")
    residual = float(np.linalg.norm((current_arr - previous_arr).reshape(-1)))
    relative_error = residual / max(reference_norm + epsilon_reg, 1.0e-300)
    return residual, reference_norm, relative_error


class StructuralSolver:
    def __init__(self, config_path, mms_target_path=None, mms_output=None):
        self.repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.config_path = config_path
        self.solid_config = load_yaml_config(config_path, "solid_params.yaml")
        self.fluid_config = load_yaml_config(config_path, "fluid_params.yaml")
        self.coupling_config = load_yaml_config(config_path, "coupling_params.yaml")
        self.mms_target_path = mms_target_path
        self.mms_output = mms_output
        self.mms_target = None
        self.moment_origin_m = np.zeros(3, dtype=float)
        # The residual assembly is shared by ordinary and MMS solves; keep
        # the optional source unset for normal runs as well as MMS runs.
        self.mms_rhs_source = None
        self._newton_step_stats = {}

        self._setup_simulation_data()
        self._setup_domain()
        self._setup_model()
        self._setup_transfer()
        self._setup_output()
        self._setup_socket()
        self._setup_history()
        if self.mms_target_path:
            self._setup_mms(self.mms_target_path)

    def _setup_mms(self, manifest_path):
        """Coupled MMS (verification/mms_2): exact initial data, source and error history."""
        sys.path.insert(0, os.path.join(self.repo_root, "verification", "mms_2"))
        from target import MMSTarget
        from solid_source import PlateMMS
        with open(manifest_path, encoding="utf-8") as stream:
            manifest = json.load(stream)
        self.mms_manifest = manifest
        # base behaviour (two_way | prescribed_structure | bc_without_surface_velocity) of
        # derived variants such as two_way_finite (coupled.py variant_overrides)
        self.mms_variant = str(manifest.get("base_variant", manifest.get("variant", "two_way")))
        target = MMSTarget.from_manifest(manifest["target"])
        load_mode = manifest["solid"]["load_mode"]
        self.mms_target = PlateMMS(target, self.model, self.solid_config,
                                   int(manifest["solid"].get("quadrature_degree", 8)), load_mode=load_mode)
        tables = manifest["tables"]
        self.mms_cheb_y = np.asarray(tables["cheb_y"], dtype=float)
        self.mms_cheb_f = np.asarray(tables["cheb_f"], dtype=float)
        self.mms_stage_times = np.asarray(tables["stage_times"], dtype=float)
        if self.mms_cheb_f.shape[0] != self.Nsteps or self.mms_stage_times.size != self.Nsteps:
            raise RuntimeError("MMS manifest line-load table does not match n_steps")
        alpha_f = float(self.model.integrator.alpha_f)
        expected = np.arange(self.Nsteps) * self.dt_value + (1.0 - alpha_f) * self.dt_value
        if not np.allclose(expected, self.mms_stage_times, rtol=0.0, atol=1.0e-12):
            raise RuntimeError("MMS manifest stage times do not match the solid alpha_f / dt")
        from dolfin import TestFunction
        self.mms_test = split(TestFunction(self.model.V))
        for field, order in ((self.model.q_old, 0), (self.model.v_old, 1), (self.model.a_old, 2)):
            field.assign(self.mms_target.project_exact(0.0, order))
        self.model.q.assign(self.model.q_old)
        out = self.mms_output or manifest["paths"].get("solid_history_dir", self.out_dir)
        os.makedirs(out, exist_ok=True)
        self.mms_history = open(os.path.join(out, "solid_mms_history.csv"), "w", newline="", encoding="utf-8")
        self.mms_history_writer = csv.writer(self.mms_history)
        self.mms_history_columns = ["step", "time_s", "stage_time_s", "fluid_time_s", "source_l2",
                                    "e_u", "e_v", "e_w", "e_theta_x", "e_theta_y", "e_w_h1", "e_theta_h1",
                                    "abs_u", "abs_v", "abs_w", "abs_theta_x", "abs_theta_y",
                                    "norm_u", "norm_w", "norm_theta", "newton_iterations"]
        self.mms_history_writer.writerow(self.mms_history_columns)
        print(f"MMS solid hook active ({self.mms_variant}, load={load_mode}): {manifest_path}")

    def _mms_prepare_step(self, i_step, data):
        """Check clocks, then assemble the source at the generalized-alpha force stage."""
        if int(data.get("step", -1)) != i_step + 1:
            raise RuntimeError(f"MMS step mismatch: fluid={data.get('step')}, solid={i_step + 1}")
        # Explicit staggering: the force received for the step t_n -> t_(n+1)
        # was computed by the fluid at t_n.
        fluid_time = float(data.get("fluid_time_s", float("nan")))
        if not math.isfinite(fluid_time) or abs(fluid_time - self.time[i_step]) > 1.0e-9 * max(self.dt_value, 1.0):
            raise RuntimeError(f"MMS clock mismatch: fluid t={fluid_time!r}, expected t_n={self.time[i_step]!r}")
        stage_time = float(self.mms_stage_times[i_step])
        self.mms_target.set_line_load(self.mms_cheb_y, self.mms_cheb_f[i_step])
        self.mms_rhs_source = assemble(self.mms_target.dynamic_source(stage_time, self.mms_test, with_load=True))
        self._mms_stage_time = stage_time
        self._mms_fluid_time = fluid_time

    def _mms_after_step(self, i_step):
        t_new = float(self.time[i_step + 1])
        if self.mms_variant == "prescribed_structure":
            # One-way verification of fluid + transfer: impose q*(t_(n+1)) exactly.
            self.model.q.assign(self.mms_target.project_exact(t_new, 0))
        errors = self.mms_target.errors(self.model.q, t_new)
        row = {"step": i_step + 1, "time_s": t_new, "stage_time_s": self._mms_stage_time,
               "fluid_time_s": self._mms_fluid_time,
               "source_l2": self.mms_rhs_source.norm("l2") if self.mms_rhs_source is not None else 0.0,
               "newton_iterations": self._newton_step_stats.get("iterations", 0), **errors}
        self.mms_history_writer.writerow([row[c] for c in self.mms_history_columns])
        self.mms_history.flush()

    def _mms_after_update(self, i_step):
        if self.mms_variant == "prescribed_structure":
            t_new = float(self.time[i_step + 1])
            for field, order in ((self.model.q_old, 0), (self.model.v_old, 1), (self.model.a_old, 2)):
                field.assign(self.mms_target.project_exact(t_new, order))

    def _setup_simulation_data(self):
        self.T = float(self.coupling_config["total_time"])
        self.Nsteps = int(
            cfg_get(self.coupling_config, "n_steps", default=cfg_get(self.coupling_config, "nsteps"))
        )
        self.dt_value = self.T / self.Nsteps
        self.dt = Constant(self.dt_value)
        self.epsilon_reg = float(cfg_get(self.coupling_config, "epsilon_reg", default=1.0e-16))

    def _setup_domain(self):
        self.n_span_comm = int(
            cfg_get(
                self.coupling_config,
                "comm_nspan",
                default=cfg_get(
                    self.fluid_config,
                    "mesh",
                    "n_span",
                    default=cfg_get(self.fluid_config, "n_span_comm", default=80),
                ),
            )
        )
        self.domain = SolidDomain(
            span=cfg_get(self.solid_config, "span"),
            root_chord=cfg_get(self.solid_config, "root_chord"),
            tip_chord=cfg_get(self.solid_config, "tip_chord"),
            thickness_ratio=cfg_get(self.solid_config, "thickness_ratio"),
            leading_edge_sweep=cfg_get(self.solid_config, "leading_edge_sweep", default=0.0),
            nx=cfg_get(self.solid_config, "nx"),
            ny=cfg_get(self.solid_config, "ny"),
            n_span_comm=self.n_span_comm,
            span_sampling_mode=cfg_get(
                self.solid_config,
                "span_sampling_mode",
                default=cfg_get(
                    self.coupling_config,
                    "span_sampling_mode",
                    default=cfg_get(self.coupling_config, "span_sampling", default="node-stride"),
                ),
            ),
            span_custom_stride=cfg_get(
                self.coupling_config,
                "custom_span_stride",
                default=os.getenv("COUPLING_SPAN_STRIDE"),
            ),
        )
        self.span = self.domain.span
        self.root_chord = self.domain.root_chord
        self.tip_chord = self.domain.tip_chord
        self.leading_edge_sweep = self.domain.leading_edge_sweep
        self.nx = self.domain.nx
        self.ny = self.domain.ny
        self.eta_span_comm = self.domain.eta_span_comm
        self.eta_span_comm_indices = self.domain.eta_span_comm_indices
        # Chord locations are read from the fluid config, the single source the
        # fluid also uses (audit F45: eta_cp used to come from an environment
        # variable on the solid side only, so the two sides could disagree).
        self.eta_cp = float(cfg_get(self.fluid_config, "eta_cp", default=0.75))
        env_eta_cp = os.getenv("COUPLING_ETA_CP")
        if env_eta_cp is not None and abs(float(env_eta_cp) - self.eta_cp) > 1e-12:
            raise ValueError(f"COUPLING_ETA_CP={env_eta_cp} disagrees with fluid eta_cp={self.eta_cp}")
        self.eta_cp_comm = np.array([self.eta_cp], dtype=float)
        # Point of application of the aerodynamic panel force (bound vortex,
        # 1/4 chord; audit F4). The received force payload must declare it.
        self.eta_force = float(cfg_get(self.fluid_config, "eta_force",
                                       default=cfg_get(self.fluid_config, "eta_bv", default=0.25)))
        self.eta_force_comm = np.array([self.eta_force], dtype=float)
        for legacy in ("work_conservative_mode", "work_conservation_mode"):
            if legacy in (self.solid_config or {}) or legacy in (self.coupling_config or {}):
                raise ValueError(
                    f"config key '{legacy}' is obsolete: the old 'work conservation' audit was an "
                    "algebraic identity (audit F14/F49). Use audit_transfer_metrics: true|false.")
        self.work_conservative_mode = bool(
            cfg_get(self.coupling_config, "audit_transfer_metrics", default=True)
        )
        self.edge_eval_xi_eps = float(os.getenv("COUPLING_EDGE_EVAL_XI_EPS", "1.0e-6"))
        self.enforce_chord_projection = bool(
            cfg_get(self.coupling_config, "enforce_chord_projection", default=False)
        )
        self.enforce_span_projection = bool(
            cfg_get(self.coupling_config, "enforce_span_projection", default=False)
        )
        self.DEBUG_IO = os.getenv("COUPLING_DEBUG_IO", "0").strip().lower() not in (
            "0",
            "false",
            "no",
        )

    def _alpha_weights(self):
        """Generalized-alpha old-state weights from alpha_inf (rho_inf).

        Explicit alpha_m/alpha_f in the config must agree with alpha_inf; the
        pair is checked for unconditional stability by the integrator.
        """
        from utils.generalized_alpha_coefficients import parameters_from_spectral_radius
        rho_inf = float(cfg_get(self.solid_config, "alpha_inf", default=0.9))
        am, af = parameters_from_spectral_radius(rho_inf)
        cfg_am = cfg_get(self.solid_config, "alpha_m", default=None)
        cfg_af = cfg_get(self.solid_config, "alpha_f", default=None)
        if cfg_am is not None and cfg_af is not None:
            cfg_am, cfg_af = float(cfg_am), float(cfg_af)
            if not (math.isclose(cfg_am, am, abs_tol=1e-9) and math.isclose(cfg_af, af, abs_tol=1e-9)):
                if "alpha_inf" in self.solid_config:
                    raise ValueError(
                        f"solid alpha_m/alpha_f = {cfg_am}/{cfg_af} disagree with alpha_inf = {rho_inf} "
                        f"(expected {am:.16g}/{af:.16g}); remove alpha_m/alpha_f or make them consistent")
                am, af = cfg_am, cfg_af
        return am, af

    def _read_validation_keys(self):
        """Heathcote-type validation keys (all off by default; flat solid_params keys).

        root_heave_amplitude (m, 0 = off), root_heave_frequency_hz,
        root_heave_ramp_periods: prescribed root heave of paper Eq. (50),
            w_root(t) = A sin^2(pi t / (2 T_r)) cos(omega t) for t < T_r, A cos(omega t) after,
            T_r = root_heave_ramp_periods / f.
        added_mass_factor (0 = off), added_mass_fluid_density (kg/m^3; default the
            fluid rho): implicit 2-D strip added mass, see ReissnerMindlinModel.added_mass_form.
        """
        sc = self.solid_config
        self.root_heave_amplitude = float(cfg_get(sc, "root_heave_amplitude", default=0.0) or 0.0)
        self.root_heave_frequency_hz = float(cfg_get(sc, "root_heave_frequency_hz", default=0.0) or 0.0)
        self.root_heave_ramp_periods = float(cfg_get(sc, "root_heave_ramp_periods", default=0.0) or 0.0)
        self.root_heave_enabled = self.root_heave_amplitude != 0.0
        if self.root_heave_enabled:
            if not self.root_heave_frequency_hz > 0.0:
                raise ValueError("root_heave_amplitude != 0 needs root_heave_frequency_hz > 0")
            if not self.root_heave_ramp_periods > 0.0:
                # Eq. (50) always ramps; without a ramp the root would start at
                # w = A while the undeformed initial geometry is sent to the fluid.
                raise ValueError("root_heave_ramp_periods must be > 0 when the root heave is on")
        self.added_mass_factor = float(cfg_get(sc, "added_mass_factor", default=0.0) or 0.0)
        rho_f = cfg_get(sc, "added_mass_fluid_density", default=None)
        if rho_f is None:
            rho_f = cfg_get(self.fluid_config, "rho", default=0.0)
        self.added_mass_fluid_density = float(rho_f)
        # Extra state-history columns (root probe, prescribed heave, added-mass
        # energy) are written only when a validation feature is on, so the
        # outputs of every other run are unchanged.
        self.validation_outputs = self.root_heave_enabled or self.added_mass_factor != 0.0

    def root_heave(self, t, order=0):
        """Prescribed root heave of Eq. (50) and its first two time derivatives."""
        A = self.root_heave_amplitude
        w = 2.0 * math.pi * self.root_heave_frequency_hz
        Tr = self.root_heave_ramp_periods / self.root_heave_frequency_hz
        if t < Tr:
            k = math.pi / Tr
            s0 = 0.5 * (1.0 - math.cos(k * t))      # sin^2(pi t / (2 Tr))
            s1 = 0.5 * k * math.sin(k * t)
            s2 = 0.5 * k * k * math.cos(k * t)
        else:
            s0, s1, s2 = 1.0, 0.0, 0.0
        c, sn = math.cos(w * t), math.sin(w * t)
        if order == 0:
            return A * s0 * c
        if order == 1:
            return A * (s1 * c - w * s0 * sn)
        return A * (s2 * c - 2.0 * w * s1 * sn - w * w * s0 * c)

    def _setup_root_heave(self):
        """Time-dependent Dirichlet condition w = w_root(t) on the clamped root edge.

        The other root DOFs stay clamped (model.bcs). The Newton increments use
        the homogeneous model.bcs, so the prescribed value set in q before the
        solve is kept. It is imposed at t_(n+1), the time level of the state the
        step produces (audit F55). Velocity and acceleration of the prescribed
        DOFs follow from the same Newmark update as every other DOF
        (update_fields), i.e. the discrete scheme is generalized-alpha applied to
        the constrained system; the initial v_0, a_0 of the root DOFs are the
        exact derivatives of Eq. (50) at t = 0.
        """
        self.root_heave_bc = None
        if not self.root_heave_enabled:
            return
        root = CompiledSubDomain("near(x[1], 0.0) && on_boundary")
        self.root_heave_value = Constant(0.0)
        self.root_heave_bc = DirichletBC(self.model.V.sub(1), self.root_heave_value, root)
        for field, order in ((self.model.q_old, 0), (self.model.v_old, 1), (self.model.a_old, 2)):
            self.root_heave_value.assign(self.root_heave(0.0, order))
            self.root_heave_bc.apply(field.vector())
        self.model.q.assign(self.model.q_old)
        f = self.root_heave_frequency_hz
        print(f"Root heave (Eq. 50): A={self.root_heave_amplitude:.6g} m, f={f:.6g} Hz, "
              f"T_ramp={self.root_heave_ramp_periods:g} periods = {self.root_heave_ramp_periods / f:.6g} s, "
              f"omega*dt={math.degrees(2.0 * math.pi * f * self.dt_value):.4g} deg")

    def _impose_root_heave(self, t_new):
        if self.root_heave_bc is None:
            return
        self.root_heave_value.assign(self.root_heave(float(t_new), 0))
        self.root_heave_bc.apply(self.model.q.vector())

    def _write_validation_setup(self):
        """Added-mass check and beam frequency estimates (solid_validation_setup.json)."""
        if not self.validation_outputs:
            return
        d = self.domain
        h = float(d.plate_thickness)
        E, nu, rho_s = float(self.model.E), float(self.model.nu), float(self.model.rho_s)
        c = 0.5 * (d.root_chord + d.tip_chord)
        D = E * h ** 3 / (12.0 * (1.0 - nu ** 2))
        m_s = rho_s * h * c
        m_a_exact = self.added_mass_factor * self.added_mass_fluid_density * math.pi * c ** 2 / 4.0
        m_a_fe = self.model.added_mass_per_span() if self.model.added_mass_enabled else 0.0
        beta1 = 1.8751040687
        f_vac = beta1 ** 2 / (2.0 * math.pi) * math.sqrt(D * c / (m_s * d.span ** 4))
        f_wet = f_vac / math.sqrt(1.0 + m_a_exact / m_s)
        info = {
            "plate_thickness_m": h, "E_Pa": E, "nu": nu, "rho_s": rho_s,
            "bending_stiffness_EI_Nm2": D * c, "plate_mass_per_span_kg_m": m_s,
            "added_mass_factor": self.added_mass_factor,
            "added_mass_fluid_density": self.added_mass_fluid_density,
            "added_mass_per_span_exact_kg_m": m_a_exact,
            "added_mass_per_span_fe_kg_m": m_a_fe,
            "added_mass_relative_error": (m_a_fe - m_a_exact) / m_a_exact if m_a_exact else float("nan"),
            "f1_vacuo_beam_estimate_hz": f_vac, "f1_wet_beam_estimate_hz": f_wet,
            "root_heave_amplitude_m": self.root_heave_amplitude,
            "root_heave_frequency_hz": self.root_heave_frequency_hz,
            "root_heave_ramp_periods": self.root_heave_ramp_periods,
            "root_heave_time_level": "t_(n+1)",
            "root_probe_xy": list(self.root_probe_xy), "tip_probe_xy": [self.tip_x, self.tip_y],
            "dt": self.dt_value, "n_steps": self.Nsteps,
        }
        print(f"Added mass: FE {m_a_fe:.6g} kg/m vs factor*rho*pi*c^2/4 = {m_a_exact:.6g} kg/m; "
              f"plate {m_s:.4g} kg/m; beam f1 vacuo {f_vac:.4g} Hz, wet {f_wet:.4g} Hz")
        with open(os.path.join(self.out_dir, "solid_validation_setup.json"), "w", encoding="utf-8") as fp:
            json.dump(info, fp, indent=2)

    def _setup_model(self):
        self._read_validation_keys()
        self.model = ReissnerMindlinModel(
            domain=self.domain,
            E=cfg_get(self.solid_config, "E"),
            nu=cfg_get(self.solid_config, "nu"),
            rho_s=cfg_get(self.solid_config, "rho_s"),
            eta_m=cfg_get(self.solid_config, "eta_m"),
            eta_k=cfg_get(self.solid_config, "eta_k"),
            kappa_shear=cfg_get(self.solid_config, "kappa_shear"),
            dt=self.dt,
            alpha_m=self._alpha_weights()[0],
            alpha_f=self._alpha_weights()[1],
            geometric_nonlinearity=cfg_get(
                self.solid_config, "geometric_nonlinearity", default=True
            ),
            include_quadratic_inplane_strain=cfg_get(
                self.solid_config, "include_quadratic_inplane_strain", default=True
            ),
            added_mass_factor=self.added_mass_factor,
            added_mass_fluid_density=self.added_mass_fluid_density,
            # small (default, moderate-rotation plate) | finite (geometrically exact
            # director plate, studies/finite_rotations/DESIGN.md)
            rotation_model=cfg_get(self.solid_config, "rotation_model", default="small"),
            rotary_inertia=cfg_get(self.solid_config, "rotary_inertia", default=None),
        )
        print(f"Plate rotation model: {self.model.rotation_model} (rotary inertia: {self.model.rotary_inertia})")
        self.model.build_residual_forms()
        self._setup_root_heave()

        self.newton_atol = float(
            cfg_get(
                self.solid_config,
                "newton_atol",
                default=os.getenv("SOLID_NEWTON_ATOL", "2.0e-4"),
            )
        )
        self.newton_rtol = float(
            cfg_get(
                self.solid_config,
                "newton_rtol",
                default=os.getenv("SOLID_NEWTON_RTOL", "3.0e-3"),
            )
        )
        self.newton_maxit = int(
            cfg_get(
                self.solid_config,
                "newton_maxiter",
                default=cfg_get(
                    self.solid_config,
                    "newton_maxit",
                    default=os.getenv("SOLID_NEWTON_MAXIT", "60"),
                ),
            )
        )
        self.force_ramp_iters = int(
            cfg_get(
                self.solid_config,
                "force_ramp_iters",
                default=os.getenv("SOLID_FORCE_RAMP_ITERS", "8"),
            )
        )
        self.newton_max_load_subdivisions = int(
            cfg_get(self.solid_config, "newton_max_load_subdivisions", default=5)
        )
        if self.newton_max_load_subdivisions < 0:
            raise ValueError("newton_max_load_subdivisions must be nonnegative")
        self.nonlinear_solver = str(
            cfg_get(self.solid_config, "nonlinear_solver", default="newton_linesearch")
        ).strip().lower()
        if self.nonlinear_solver == "newton_line_search":
            self.nonlinear_solver = "newton_linesearch"
        if self.nonlinear_solver not in ("newton_linesearch", "regularized_newton"):
            raise ValueError(
                "nonlinear_solver must be 'newton_linesearch' or 'regularized_newton'"
            )
        self.newton_max_backtracks = int(
            cfg_get(self.solid_config, "newton_max_backtracks", default=12)
        )
        self.newton_armijo_c1 = float(
            cfg_get(self.solid_config, "newton_armijo_c1", default=1.0e-4)
        )
        self.regularized_newton_initial_lambda = float(
            cfg_get(self.solid_config, "regularized_newton_initial_lambda", default=1.0e-6)
        )
        self.regularized_newton_lambda_growth = float(
            cfg_get(self.solid_config, "regularized_newton_lambda_growth", default=10.0)
        )
        self.regularized_newton_lambda_decay = float(
            cfg_get(self.solid_config, "regularized_newton_lambda_decay", default=0.25)
        )
        self.regularized_newton_max_attempts = int(
            cfg_get(self.solid_config, "regularized_newton_max_attempts", default=8)
        )
        if self.regularized_newton_initial_lambda <= 0.0:
            raise ValueError("regularized_newton_initial_lambda must be positive")
        if self.regularized_newton_lambda_growth <= 1.0:
            raise ValueError("regularized_newton_lambda_growth must exceed one")
        if not 0.0 < self.regularized_newton_lambda_decay <= 1.0:
            raise ValueError("regularized_newton_lambda_decay must lie in (0, 1]")
        if self.regularized_newton_max_attempts < 1:
            raise ValueError("regularized_newton_max_attempts must be at least one")
        self._regularization_reference_matrix = None

        # Interface DOFs are matched by coordinate inside CouplingTransfer (F9).
        self.n_structural_dof = int(self.model.V.dim())
        # Time level of the aerodynamic load in the generalized-alpha step (F8).
        # The fluid force is available at t_n, the stage needs it at
        # t_n + (1 - alpha_f) dt: "extrapolated" uses F_n + (1-alpha_f)(F_n - F_{n-1})
        # (second order), "t_n" uses F_n (first order, the previous behaviour).
        self.load_time_level = str(cfg_get(self.solid_config, "load_time_level", default="extrapolated")).strip().lower()
        if self.load_time_level not in ("extrapolated", "t_n"):
            raise ValueError("load_time_level must be 'extrapolated' or 't_n'")

    def _setup_transfer(self):
        self.transfer = CouplingTransfer(
            domain=self.domain,
            model=self.model,
            eta_span_comm=self.eta_span_comm,
            eta_cp=self.eta_cp,
            eta_force=self.eta_force,
            force_transfer_mode=cfg_get(
                self.coupling_config, "force_transfer_mode", default="rbf"
            ),
            displacement_transfer_mode=cfg_get(
                self.coupling_config, "displacement_transfer_mode", default="rbf"
            ),
            crm_moment_conservative=cfg_get(
                self.coupling_config, "crm_moment_conservative", default=True
            ),
            # Opt-in 4th MC-CRM constraint (zero mixed second moment about the
            # force point): makes twist work conservation second order on
            # non-matching meshes (studies/work_conservation/THEORY.md).
            crm_mixed_moment_constraint=bool(cfg_get(
                self.coupling_config, "crm_mixed_moment_constraint", default=False)),
            # line_mccrm only: 2 = P2 trace DOFs (consistent), 1 = vertex-only diagnostic.
            line_trace_degree=int(cfg_get(self.coupling_config, "line_trace_degree", default=2)),
            # rbf only: cg1 = interface vertices (default), p2_trace = P2 vertices + edge midpoints.
            rbf_source_space=str(cfg_get(self.coupling_config, "rbf_source_space", default="cg1")),
            rbf_radius=cfg_get(self.coupling_config, "rbf_radius", default=0.08),
            rbf_neighbors=cfg_get(self.coupling_config, "rbf_neighbors", default=24),
            max_abs_force_component=cfg_get(
                self.coupling_config, "max_abs_force_component", default=None
            ),
            edge_eval_xi_eps=self.edge_eval_xi_eps,
            work_conservative_mode=self.work_conservative_mode,
            enforce_chord_projection=self.enforce_chord_projection,
            enforce_span_projection=self.enforce_span_projection,
            debug_io=self.DEBUG_IO,
        )
        self.force_transfer_mode = self.transfer.force_transfer_mode
        self.displacement_transfer_mode = self.transfer.displacement_transfer_mode
        print(f"Solid force transfer mode: {self.force_transfer_mode}")
        print(f"Solid displacement transfer mode: {self.displacement_transfer_mode}")
        print(
            "CRM moment constraint: "
            f"{self.transfer.crm_moment_conservative if self.force_transfer_mode == 'crm' else 'not applicable'}"
        )
        if self.transfer.crm_moment_operator_stats is not None:
            print(
                "CRM moment operator setup audit: "
                f"minimum active weight={self.transfer.crm_moment_operator_stats['minimum_active_weight']:.3e}, "
                f"max constraint residual="
                f"{self.transfer.crm_moment_operator_stats['maximum_constraint_residual']:.3e}"
            )
        if self.transfer.line_operator is not None:
            print(f"Line force transfer (line_mccrm): {self.transfer.line_operator.stats}")
        self.crm_transfer_matrix = self.transfer.crm_transfer_matrix
        self.crm_panel_areas = self.transfer.crm_panel_areas
        self.crm_panel_polys = self.transfer.crm_panel_polys
        self.cp_targets = self.transfer.cp_targets
        self.force_targets = self.transfer.force_targets
        self.le_targets = self.transfer.le_targets
        self.te_targets = self.transfer.te_targets
        self.interface_node_ids = self.transfer.interface_node_ids
        self.interface_coords = self.transfer.interface_coords
        self.interface_tree = self.transfer.interface_tree
        self.A_diag = self.transfer.A_diag
        self.S_lumped = self.transfer.S_lumped

    def _setup_output(self):
        results_root = cfg_get(self.solid_config, "results_root", default=os.path.join(self.repo_root, "results"))
        solid_output_dir = cfg_get(
            self.solid_config,
            "output_dir",
            default=os.path.join(
                "solid", cfg_get(self.solid_config, "output_run_name", default="v18_reissner_mindlin_plate")
            ),
        )
        if os.path.isabs(results_root):
            base_results_root = results_root
        else:
            base_results_root = os.path.join(self.repo_root, results_root)
        if os.path.isabs(solid_output_dir):
            self.out_dir = solid_output_dir
        else:
            self.out_dir = os.path.join(base_results_root, solid_output_dir)
        os.makedirs(self.out_dir, exist_ok=True)

        self.xdmf_path = os.path.join(
            self.out_dir,
            cfg_get(self.solid_config, "xdmf_filename", default="elastodynamics-results.xdmf"),
        )
        self.xdmf_file = XDMFFile(self.xdmf_path)
        self.xdmf_file.parameters["flush_output"] = True
        self.xdmf_file.parameters["functions_share_mesh"] = True
        self.xdmf_file.parameters["rewrite_function_mesh"] = False

        self.mesh_pvd_path = os.path.join(
            self.out_dir, cfg_get(self.solid_config, "mesh_pvd_filename", default="solid_mesh.pvd")
        )
        self.q_pvd_path = os.path.join(
            self.out_dir, cfg_get(self.solid_config, "q_pvd_filename", default="plate_state.pvd")
        )
        self.sig_pvd_path = os.path.join(
            self.out_dir,
            cfg_get(self.solid_config, "sig_pvd_filename", default="membrane_stress.pvd"),
        )
        self.mesh_pvd = File(self.mesh_pvd_path)
        self.q_pvd = File(self.q_pvd_path)
        self.sig_pvd = File(self.sig_pvd_path)
        self.mesh_pvd << self.domain.mesh
        # Stride of the XDMF/PVD field files (they cost ~5-20 MB per step on
        # study meshes). 1 keeps the previous behaviour.
        self.field_output_every = int(cfg_get(self.solid_config, "field_output_every", default=1))
        if self.field_output_every < 0:
            raise ValueError("field_output_every must be >= 0 (0 = final state only)")
        self.geometry_consistency_path = os.path.join(
            self.out_dir,
            cfg_get(self.solid_config, "geometry_consistency_filename", default="cp_geometry_consistency.txt"),
        )
        self.geometry_consistency_fp = open(self.geometry_consistency_path, "w")
        self.geometry_consistency_fp.write(
            "# step time station x y z u_ref_x u_ref_y u_ref_z u_geom_x u_geom_y u_geom_z "
            "u_linear_ref_x u_linear_ref_y u_linear_ref_z total_err_x total_err_y total_err_z "
            "total_err_norm representation_err_x representation_err_y representation_err_z "
            "representation_err_norm mapping_err_x mapping_err_y mapping_err_z mapping_err_norm\\n"
        )
        self.state_history_path = os.path.join(self.out_dir, "solid_state_history.csv")
        self.state_history_fp = open(self.state_history_path, "w", newline="", encoding="utf-8")
        self.state_history_writer = csv.writer(self.state_history_fp)
        state_header = ["step", "time_s", "E_elas_J", "E_kin_J", "E_damp_J", "E_total_J",
                        "surface_strain_rms", "surface_strain_max", "membrane_stress_max_N_per_m",
                        "newton_iterations", "newton_residual_norm", "newton_relative_residual", "newton_load_stages"]
        for loc in ("tip", "midspan", "leading_edge_midspan"):
            for field in ("u", "v", "w", "theta_x", "theta_y"):
                for deriv in ("displacement", "velocity", "acceleration"):
                    state_header.append(f"{loc}_{field}_{deriv}")
        if self.validation_outputs:
            # Appended (existing columns keep their positions): root probe at the
            # same chord station as the tip probe (Heathcote / legacy validation:
            # x = x_le + 0.75 c, y = 0), the prescribed Eq. (50) heave, and the
            # kinetic energy of the implicit added mass.
            for field in ("u", "v", "w", "theta_x", "theta_y"):
                for deriv in ("displacement", "velocity", "acceleration"):
                    state_header.append(f"root_{field}_{deriv}")
            state_header += ["root_heave_prescribed_m", "root_heave_prescribed_velocity_m_s",
                             "root_heave_prescribed_acceleration_m_s2", "E_kin_added_mass_J"]
        self.state_history_writer.writerow(state_header)

    def _write_fields_this_step(self, i_step):
        n = self.field_output_every
        last = i_step == self.Nsteps - 1
        return last if n == 0 else ((i_step + 1) % n == 0 or last)

    def _setup_socket(self):
        print("Connecting solid to coupling server...")
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        coupling_host = str(
            cfg_get(self.coupling_config, "host", default=os.getenv("COUPLING_HOST", "127.0.0.1"))
        )
        coupling_port = int(
            cfg_get(self.coupling_config, "port", default=os.getenv("COUPLING_PORT", "9000"))
        )
        self.sock.connect((coupling_host, coupling_port))
        self.sock_file = self.sock.makefile("r")
        self.sock.sendall((json.dumps({"role": "solid"}) + "\n").encode())
        print("Solid connected.")

    def _setup_history(self):
        self.time = np.linspace(0.0, self.T, self.Nsteps + 1)
        self.u_tip = np.zeros((self.Nsteps + 1,), dtype=float)
        self.surface_strain_percent = np.zeros((self.Nsteps,), dtype=float)
        self.strain_increase_percentage_points = np.zeros((self.Nsteps,), dtype=float)
        self.initial_surface_strain_rms = self.model.compute_surface_strain_rms()
        self.energies = np.zeros((self.Nsteps + 1, 4), dtype=float)
        self.surface_strain_max = np.full((self.Nsteps,), np.nan, dtype=float)
        self.membrane_stress_max = np.full((self.Nsteps,), np.nan, dtype=float)
        self.newton_iterations = np.zeros((self.Nsteps,), dtype=int)
        self.newton_residual_norm = np.full((self.Nsteps,), np.nan, dtype=float)
        self.newton_relative_residual = np.full((self.Nsteps,), np.nan, dtype=float)
        self.newton_load_stages = np.zeros((self.Nsteps,), dtype=int)
        self.step_walltime = np.full((self.Nsteps,), np.nan, dtype=float)
        self.E_damp_acc = 0.0
        self.forces_prev = None
        self.interface_work_solid = np.full((self.Nsteps,), np.nan, dtype=float)
        self.interface_work_solid_applied = np.full((self.Nsteps,), np.nan, dtype=float)
        self.ext_force_prev = None
        self.operator_adjointness_error = self._operator_adjointness_check()
        self.force_transfer_relative_errors = np.full((self.Nsteps,), np.nan, dtype=float)
        self.moment_transfer_relative_errors = np.full((self.Nsteps,), np.nan, dtype=float)
        self.force_transfer_residual_norms = np.full((self.Nsteps,), np.nan, dtype=float)
        self.moment_transfer_residual_norms = np.full((self.Nsteps,), np.nan, dtype=float)
        # F46: moment residual components about the global origin and the
        # pitching residual about the root quarter chord, normalised by |sum Fz| c_root.
        self.moment_transfer_residual_vectors = np.full((self.Nsteps, 3), np.nan, dtype=float)
        self.pitching_moment_relative_errors = np.full((self.Nsteps,), np.nan, dtype=float)
        self.cp_geometry_rms_errors = np.full((self.Nsteps,), np.nan, dtype=float)
        self.cp_geometry_max_errors = np.full((self.Nsteps,), np.nan, dtype=float)
        self.cp_geometry_relative_rms_errors = np.full((self.Nsteps,), np.nan, dtype=float)
        self.cp_geometry_reference_rms = np.full((self.Nsteps,), np.nan, dtype=float)
        self.cp_chord_representation_rms_errors = np.full((self.Nsteps,), np.nan, dtype=float)
        self.cp_geometry_mapping_rms_errors = np.full((self.Nsteps,), np.nan, dtype=float)
        self.force_residuals = np.full((self.Nsteps,), np.nan, dtype=float)
        self.force_reference_norms = np.full((self.Nsteps,), np.nan, dtype=float)
        self.force_relative_errors = np.full((self.Nsteps,), np.nan, dtype=float)
        self.force_transfer_apply_times = np.full((self.Nsteps,), np.nan, dtype=float)
        self.geometry_transfer_apply_times = np.full((self.Nsteps,), np.nan, dtype=float)
        self.solid_solve_times = np.full((self.Nsteps,), np.nan, dtype=float)
        self.solid_io_times = np.full((self.Nsteps,), np.nan, dtype=float)
        self.geometry_residuals = np.full((self.Nsteps,), np.nan, dtype=float)
        self.geometry_reference_norms = np.full((self.Nsteps,), np.nan, dtype=float)
        self.geometry_relative_errors = np.full((self.Nsteps,), np.nan, dtype=float)
        self.prev_geometry_sent = None
        self.ext_force_vec_template = self.model.q.vector().copy()
        self.ext_force_vec_template.zero()
        self.tip_x = self.domain.x_leading_edge_at(self.span) + self.eta_cp * self.domain.chord_at(self.span)
        self.tip_y = self.span - 1.0e-8
        self.root_probe_xy = (self.domain.x_leading_edge_at(0.0) + self.eta_cp * self.domain.chord_at(0.0), 0.0)
        self._write_validation_setup()
        self.zero_payload = [[0.0, 0.0, 0.0] for _ in range(self.transfer.cp_targets.shape[0])]
        self.cp_reference_payload = self.transfer.cp_targets.tolist()
        self.le_reference_payload = self.transfer.le_targets.tolist()
        self.te_reference_payload = self.transfer.te_targets.tolist()

    def _operator_adjointness_check(self, seed=12345):
        """Relative mismatch of (C^T du).F vs du.(C F) for random du, F.

        This is what the old per-step 'incremental work conservation' metric
        measured: for any linear transfer whose displacement side is the
        transpose of its load side it is round-off (~1e-16) by construction, so
        it is reported once, as an operator check, not as energy conservation
        (audit F14). The physical interface energy balance is computed by the
        coupler from the fluid force and the motion of its application points.
        """
        rng = np.random.default_rng(seed)
        n_nodes = len(self.transfer.load_trace_dofs[0])   # = interface nodes for crm / rbf
        n_panels = len(self.eta_span_comm)
        du = rng.standard_normal((n_nodes, 3))
        F = rng.standard_normal((n_panels, 3))
        _, nodal = self.transfer.apply_force_transfer(F)
        dcp = self.transfer.cp_displacements_for_force_work(du)
        wf = float(np.sum(dcp * (F * self.A_diag[:, None])))
        ws = float(np.sum(du * nodal))
        return abs(wf - ws) / max(abs(wf), abs(ws), 1e-300)

    def _send_initial_geometry(self):
        init_msg = {
            "step": 0,
            "dt": self.dt_value,
            "ttot": self.T,
            "nsteps": self.Nsteps,
            "n_span": len(self.eta_span_comm),
            "n_chord": 1,
            "indexing": "span-major",
            "eta_span": self.eta_span_comm.tolist(),
            "eta_chord": self.eta_cp_comm.tolist(),
            "geometry": self.zero_payload,
            "geometry_le": self.zero_payload,
            "geometry_te": self.zero_payload,
            "geometry_cp_absolute": self.cp_reference_payload,
            "geometry_le_absolute": self.le_reference_payload,
            "geometry_te_absolute": self.te_reference_payload,
            "rotation": self.zero_payload,
            "rotation_le": self.zero_payload,
            "rotation_te": self.zero_payload,
            "surface_strain_percent": 100.0 * self.initial_surface_strain_rms,
            "strain_increase_percentage_points": 0.0,
        }
        self.sock.sendall((json.dumps(init_msg) + "\n").encode())
        print("Initial zero geometry sent.")

    def _assemble_equilibrium_residual(self, ext_force_vec, load_factor):
        """Return minus the fixed-load residual, with Dirichlet rows imposed."""
        residual = assemble(self.model.residual)
        rhs = residual.copy()
        rhs *= -1.0
        rhs.axpy(float(load_factor), ext_force_vec)
        if self.mms_rhs_source is not None:
            rhs.axpy(1.0, self.mms_rhs_source)
        for bc in self.model.bcs:
            bc.apply(rhs)
        return rhs

    def _regularization_reference(self):
        """Reference stiffness used by regularized Newton, assembled once."""
        if self._regularization_reference_matrix is None:
            K_ref = assemble(self.model.stiffness_form(self.model.dq_trial, self.model.q_test))
            for bc in self.model.bcs:
                bc.apply(K_ref)
            self._regularization_reference_matrix = K_ref
        return self._regularization_reference_matrix

    def _line_search(self, q_before, delta_q, ext_force_vec, load_factor, residual_norm):
        """Armijo backtracking on the residual-norm-squared merit function."""
        for backtrack in range(self.newton_max_backtracks + 1):
            step_fraction = 0.5 ** backtrack
            self.model.q.vector().set_local(q_before + step_fraction * delta_q)
            self.model.q.vector().apply("insert")
            trial_norm = self._assemble_equilibrium_residual(ext_force_vec, load_factor).norm("l2")
            sufficient_decrease = trial_norm <= (1.0 - self.newton_armijo_c1 * step_fraction) * residual_norm
            if np.isfinite(trial_norm) and sufficient_decrease:
                return True, step_fraction, trial_norm, backtrack
        self.model.q.vector().set_local(q_before)
        self.model.q.vector().apply("insert")
        return False, 0.0, residual_norm, self.newton_max_backtracks + 1

    def _solve_nonlinear_load_stage(self, ext_force_vec, load_factor, regularization_lambda):
        """Solve one fixed external-load continuation stage."""
        r0 = None
        r_norm = np.inf
        for newton_it in range(self.newton_maxit):
            A = assemble(self.model.jacobian)
            rhs = self._assemble_equilibrium_residual(ext_force_vec, load_factor)
            for bc in self.model.bcs:
                bc.apply(A)
            r_norm = rhs.norm("l2")
            if r0 is None:
                r0 = max(r_norm, 1.0e-16)
            r_rel = r_norm / r0
            if r_norm <= self.newton_atol or r_rel <= self.newton_rtol:
                self._newton_stage_stats.append({
                    "iterations": newton_it,
                    "residual_norm": float(r_norm),
                    "relative_residual": float(r_rel),
                })
                return regularization_lambda

            q_before = self.model.q.vector().get_local().copy()
            accepted = False
            if self.nonlinear_solver == "newton_linesearch":
                self.model.linear_solver.solve(A, self.model.dq_newton.vector(), rhs)
                accepted, step_fraction, trial_norm, backtracks = self._line_search(
                    q_before,
                    self.model.dq_newton.vector().get_local(),
                    ext_force_vec,
                    load_factor,
                    r_norm,
                )
            else:
                for regularization_attempt in range(self.regularized_newton_max_attempts):
                    A_reg = A.copy()
                    A_reg.axpy(regularization_lambda, self._regularization_reference(), False)
                    for bc in self.model.bcs:
                        bc.apply(A_reg)
                    self.model.linear_solver.solve(A_reg, self.model.dq_newton.vector(), rhs)
                    accepted, step_fraction, trial_norm, backtracks = self._line_search(
                        q_before,
                        self.model.dq_newton.vector().get_local(),
                        ext_force_vec,
                        load_factor,
                        r_norm,
                    )
                    if accepted:
                        regularization_lambda *= self.regularized_newton_lambda_decay
                        break
                    regularization_lambda *= self.regularized_newton_lambda_growth

            if not accepted:
                raise RuntimeError(
                    f"{self.nonlinear_solver} line search failed: load_factor={load_factor:.3e}, "
                    f"iteration={newton_it + 1}, residual={r_norm:.4e}, "
                    f"backtracks={backtracks}"
                )
            if self.DEBUG_IO:
                print(
                    f"{self.nonlinear_solver}: load={load_factor:.3f}, Newton={newton_it + 1}, "
                    f"step={step_fraction:.3e}, backtracks={backtracks}, "
                    f"residual={r_norm:.3e}->{trial_norm:.3e}"
                )

        raise RuntimeError(
            f"{self.nonlinear_solver} failed: load_factor={load_factor:.3e}, "
            f"residual={r_norm:.6e}, relative={r_rel:.6e}, "
            f"atol={self.newton_atol:.2e}, rtol={self.newton_rtol:.2e}, "
            f"maxit={self.newton_maxit}"
        )

    def _solve_newton_step(self, ext_force_vec):
        """Solve the step with bounded adaptive load continuation.

        A failed continuation stage restores its starting displacement and
        bisects that load interval. This gives Newton a closer initial guess
        without changing the physical time step or accepting a nonconverged
        state.
        """
        self._newton_stage_stats = []
        n_load_stages = max(1, self.force_ramp_iters)
        regularization_lambda = self.regularized_newton_initial_lambda
        pending = [(float(stage) / float(n_load_stages), 0)
                   for stage in range(1, n_load_stages + 1)]
        current_load_factor = 0.0
        load_subdivisions = 0
        while pending:
            load_factor, subdivision_depth = pending.pop(0)
            stage_start = self.model.q.vector().get_local().copy()
            try:
                regularization_lambda = self._solve_nonlinear_load_stage(
                    ext_force_vec, load_factor, regularization_lambda
                )
            except RuntimeError as exc:
                self.model.q.vector().set_local(stage_start)
                self.model.q.vector().apply("insert")
                if subdivision_depth >= self.newton_max_load_subdivisions:
                    raise RuntimeError(
                        f"Newton continuation failed at load_factor={load_factor:.6g} "
                        f"after {load_subdivisions} load-interval subdivisions; "
                        "state restored to the start of the failed interval"
                    ) from exc
                midpoint = 0.5 * (current_load_factor + load_factor)
                if midpoint <= current_load_factor or midpoint >= load_factor:
                    raise RuntimeError(
                        f"Newton continuation cannot subdivide load interval "
                        f"[{current_load_factor:.6g}, {load_factor:.6g}]"
                    ) from exc
                load_subdivisions += 1
                print(
                    f"Newton continuation retry: step load interval "
                    f"[{current_load_factor:.6g}, {load_factor:.6g}] failed; "
                    f"subdividing at {midpoint:.6g} "
                    f"({load_subdivisions}/{self.newton_max_load_subdivisions} retries)"
                )
                pending.insert(0, (load_factor, subdivision_depth + 1))
                pending.insert(0, (midpoint, subdivision_depth + 1))
                continue
            current_load_factor = load_factor
        stages = self._newton_stage_stats
        self._newton_step_stats = {
            "iterations": sum(stage["iterations"] for stage in stages),
            "residual_norm": stages[-1]["residual_norm"] if stages else float("nan"),
            "relative_residual": stages[-1]["relative_residual"] if stages else float("nan"),
            "load_stages": len(stages),
            "load_subdivisions": load_subdivisions,
        }

    def _sample_state_history(self, step, time_s, energies, strain_rms, strain_max, stress_max):
        """Write physical state/derivative samples at representative plate locations."""
        points = {
            "tip": (self.tip_x, self.tip_y),
            "midspan": (self.domain.x_leading_edge_at(0.5 * self.span) + 0.5 * self.domain.chord_at(0.5 * self.span), 0.5 * self.span),
            "leading_edge_midspan": (self.domain.x_leading_edge_at(0.5 * self.span), 0.5 * self.span),
        }
        if self.validation_outputs:
            points["root"] = self.root_probe_xy
        row = [int(step), float(time_s), *map(float, energies), float(strain_rms),
               float(strain_max), float(stress_max), self._newton_step_stats.get("iterations", 0),
               self._newton_step_stats.get("residual_norm", float("nan")),
               self._newton_step_stats.get("relative_residual", float("nan")),
               self._newton_step_stats.get("load_stages", 0)]
        for x, y in points.values():
            point = Point(float(x), float(y))
            values = []
            for field in (self.model.q_old, self.model.v_old, self.model.a_old):
                try:
                    vals = np.asarray(field(point), dtype=float).reshape(-1)
                    values.append(vals[:5])
                except (RuntimeError, ValueError):
                    values.append(np.full(5, np.nan))
            for component in range(5):
                row.extend([float(values[0][component]), float(values[1][component]), float(values[2][component])])
        if self.validation_outputs:
            if self.root_heave_enabled:
                row += [self.root_heave(float(time_s), k) for k in range(3)]
            else:
                row += [0.0, 0.0, 0.0]
            row.append(float(self.model.compute_added_mass_kinetic_energy()))
        self.state_history_writer.writerow(row)
        self.state_history_fp.flush()

    def run(self):
        self._send_initial_geometry()

        for i_step in range(self.Nsteps):
            solid_step_time = float("nan")
            print(f"Solid step {i_step + 1}/{self.Nsteps}: waiting for force...")
            line = self.sock_file.readline()
            if line == "":
                raise RuntimeError("Coupling server disconnected while sending force data")

            data = json.loads(line)
            step_start = perf_counter()
            if self.mms_target is not None:
                self._mms_prepare_step(i_step, data)
            self.force_residuals[i_step] = optional_float(data, "force_increment")
            self.force_reference_norms[i_step] = optional_float(data, "force_reference_norm")
            self.force_relative_errors[i_step] = optional_float(data, "force_relative_increment")
            received_eta_chord = data.get("eta_chord")
            if received_eta_chord is not None and (
                len(received_eta_chord) != 1 or abs(float(received_eta_chord[0]) - self.eta_force) > 1e-12
            ):
                raise ValueError(
                    f"fluid force payload acts at eta_chord={received_eta_chord}, solid expects "
                    f"eta_force={self.eta_force} (audit F4/F45)")
            forces, used_structured_force = self.transfer.parse_force_payload(
                data, len(self.eta_span_comm), 1, self.eta_span_comm, self.eta_force_comm
            )
            if not np.isfinite(forces).all():
                raise RuntimeError(f"Non-finite force data at solid step {i_step + 1}")
            forces_unsteady = None
            if data.get("force_unsteady") is not None:
                # Same span resampling as the total force, so total - unsteady
                # refers to the same stations.
                fu, _ = self.transfer.parse_force_payload(
                    {**data, "force": data["force_unsteady"]}, len(self.eta_span_comm), 1,
                    self.eta_span_comm, self.eta_force_comm)
                if fu.shape != forces.shape:
                    raise ValueError(f"force_unsteady shape {fu.shape} != force shape {forces.shape}")
                if np.any(fu != 0.0):
                    forces_unsteady = fu

            if i_step == 0:
                if used_structured_force:
                    print(
                        f"Solid: received structured force payload ({len(self.eta_span_comm)}x1)"
                    )
                else:
                    print("Solid: received legacy force payload and resampled to coupling stations")

            # Forces arrive already relaxed by the coupler (the only place where
            # under-relaxation is applied; audit F43).
            forces_eff = forces
            self.forces_prev = forces_eff.copy()

            force_transfer_apply_start = perf_counter()
            _, nodal_forces = self.transfer.apply_force_transfer(forces_eff, forces_unsteady)
            force_transfer_apply_time = perf_counter() - force_transfer_apply_start
            self.force_transfer_apply_times[i_step] = force_transfer_apply_time
            if not np.isfinite(nodal_forces).all():
                raise RuntimeError(f"Non-finite mapped nodal forces at solid step {i_step + 1}")

            ext_force_vec = self.ext_force_vec_template.copy()
            ext_force_vec.zero()
            self.transfer.add_nodal_forces_to_rhs_plate(ext_force_vec, nodal_forces)

            # F8: evaluate the load at the generalized-alpha stage time.
            af = float(self.model.integrator.alpha_f)
            if self.load_time_level == "extrapolated" and self.ext_force_prev is not None:
                ext_applied = ext_force_vec.copy()
                ext_applied *= (2.0 - af)
                ext_applied.axpy(-(1.0 - af), self.ext_force_prev)
            else:
                ext_applied = ext_force_vec
            self.ext_force_prev = ext_force_vec.copy()

            solid_solve_start = perf_counter()
            # Prescribed root heave at t_(n+1) (Eq. 50; no-op when off).
            self._impose_root_heave(self.time[i_step + 1])
            if self.mms_target is not None and self.mms_variant == "prescribed_structure":
                self._newton_step_stats = {"iterations": 0, "residual_norm": 0.0,
                                           "relative_residual": 0.0, "load_stages": 0}
            else:
                self._solve_newton_step(ext_applied)
            self.newton_iterations[i_step] = int(self._newton_step_stats.get("iterations", 0))
            self.newton_residual_norm[i_step] = self._newton_step_stats.get("residual_norm", np.nan)
            self.newton_relative_residual[i_step] = self._newton_step_stats.get("relative_residual", np.nan)
            self.newton_load_stages[i_step] = int(self._newton_step_stats.get("load_stages", 0))
            if self.mms_target is not None:
                self._mms_after_step(i_step)
            solid_solve_time = perf_counter() - solid_solve_start
            self.solid_solve_times[i_step] = solid_solve_time

            # F14: work done on the structure over [t_n, t_n+1] by the load the
            # coupler sent, after force transfer and DOF insertion, using the
            # actual global DOF increment (independent of interface index maps).
            # The fluid side of the same interval is computed by the coupler
            # from the fluid force and the motion of its force-application
            # points; the difference is the interface energy defect.
            dq = self.model.q.vector().copy()
            dq.axpy(-1.0, self.model.q_old.vector())
            self.interface_work_solid[i_step] = float(ext_force_vec.inner(dq))
            self.interface_work_solid_applied[i_step] = float(ext_applied.inner(dq))

            if self.work_conservative_mode:
                (
                    _force_fluid,
                    _force_solid,
                    _moment_fluid,
                    _moment_solid,
                    force_residual,
                    moment_residual,
                    force_rel_error,
                    moment_rel_error,
                ) = self.transfer.wrench_transfer_metrics(
                    (self.force_targets if forces_unsteady is None else
                     np.vstack((self.force_targets, self.transfer.unsteady_force_targets))),
                    ((forces_eff * self.A_diag[:, None]) if forces_unsteady is None else
                     np.vstack((forces_eff - forces_unsteady, forces_unsteady))),
                    (
                        np.column_stack(
                            (
                                self.transfer.crm_backend.force_dof_coords,
                                np.zeros(self.transfer.crm_backend.force_dof_coords.shape[0]),
                            )
                        )
                        if self.force_transfer_mode == "crm"
                        else (np.column_stack((self.transfer.load_coords,
                                               np.zeros(self.transfer.load_coords.shape[0])))
                              if (self.force_transfer_mode == "line_mccrm"
                                  or self.transfer.rbf_source_space == "p2_trace")
                              else self.interface_coords)
                    ),
                    nodal_forces,
                    epsilon_reg=self.epsilon_reg,
                    moment_origin=self.moment_origin_m,
                )
                self.force_transfer_residual_norms[i_step] = np.linalg.norm(force_residual)
                self.moment_transfer_residual_norms[i_step] = np.linalg.norm(moment_residual)
                self.force_transfer_relative_errors[i_step] = force_rel_error
                self.moment_transfer_relative_errors[i_step] = moment_rel_error
                c_root = float(self.domain.chord_at(0.0))
                p_qc = np.array([self.domain.x_leading_edge_at(0.0) + 0.25 * c_root, 0.0, 0.0])
                r_m = np.asarray(moment_residual, dtype=float).reshape(3)
                r_f = np.asarray(force_residual, dtype=float).reshape(3)
                r_m_qc = r_m - np.cross(p_qc - self.moment_origin_m, r_f)
                fz_total = abs(float(np.asarray(_force_fluid, dtype=float).reshape(3)[2]))
                self.moment_transfer_residual_vectors[i_step] = r_m
                self.pitching_moment_relative_errors[i_step] = (
                    r_m_qc[1] / max(fz_total * c_root, self.epsilon_reg))
                if i_step == 0 or (i_step + 1) % 20 == 0:
                    print(
                        f"Transfer audit step {i_step + 1}: "
                        f"force/moment rel_err={force_rel_error:.3e}/{moment_rel_error:.3e}"
                    )

            force_transfer_msg = {
                "type": "force_transfer_diagnostics",
                "step": i_step + 1,
                "solid_time_end_s": float(self.time[i_step + 1]),
                "force_transfer_apply_time": force_transfer_apply_time,
                "interface_work_solid": self.interface_work_solid[i_step],
                "interface_work_solid_applied_load": self.interface_work_solid_applied[i_step],
                "load_time_level": self.load_time_level,
                "operator_adjointness_relative_error": self.operator_adjointness_error,
                "n_structural_dof": self.n_structural_dof,
                "force_transfer_residual_norm": self.force_transfer_residual_norms[i_step],
                "force_transfer_relative_error": self.force_transfer_relative_errors[i_step],
                "moment_transfer_residual_norm": self.moment_transfer_residual_norms[i_step],
                "moment_transfer_relative_error": self.moment_transfer_relative_errors[i_step],
                "crm_setup_time": self.transfer.crm_setup_time,
                "rbf_setup_time": self.transfer.rbf_setup_time,
                "geometry_rbf_setup_time": self.transfer.geometry_rbf_setup_time,
                "geometry_crm_setup_time": self.transfer.geometry_crm_setup_time,
                "force_transfer_mode": self.force_transfer_mode,
                "displacement_transfer_mode": self.displacement_transfer_mode,
                "crm_moment_conservative": self.transfer.crm_moment_conservative,
                "crm_mixed_moment_constraint": self.transfer.crm_mixed_moment_constraint,
                "line_transfer_stats": (self.transfer.line_operator.stats
                                        if self.transfer.line_operator is not None else None),
                "crm_mixed_moment_fallback_panels": (
                    self.transfer.crm_moment_operator_stats.get("mixed_moment_fallback_panels")
                    if self.transfer.crm_moment_operator_stats is not None else None),
                "crm_max_abs_mixed_second_moment_m2": (
                    self.transfer.crm_moment_operator_stats.get("max_abs_mixed_second_moment_m2")
                    if self.transfer.crm_moment_operator_stats is not None else None),
                # F48: the minimum over positive weights hides clamping; report the fractions.
                "crm_clamped_weight_fraction": (
                    self.transfer.crm_moment_operator_stats.get("clamped_weight_fraction")
                    if self.transfer.crm_moment_operator_stats is not None else None),
                "crm_unloaded_node_fraction": (
                    self.transfer.crm_moment_operator_stats.get("unloaded_node_fraction")
                    if self.transfer.crm_moment_operator_stats is not None else None),
                "moment_transfer_residual_vector": [float(v) for v in self.moment_transfer_residual_vectors[i_step]],
                "pitching_moment_relative_error": float(self.pitching_moment_relative_errors[i_step]),
                "eta_force": self.eta_force,
                "rotation_model": self.model.rotation_model,
                "rotary_inertia": self.model.rotary_inertia,
                "crm_minimum_active_force_weight": (
                    self.transfer.crm_moment_operator_stats["minimum_active_weight"]
                    if self.transfer.crm_moment_operator_stats is not None else None
                ),
                "crm_max_moment_constraint_residual": (
                    self.transfer.crm_moment_operator_stats["maximum_constraint_residual"]
                    if self.transfer.crm_moment_operator_stats is not None else None
                ),
                "rbf_radius": self.transfer.rbf_radius,
                "rbf_source_space": self.transfer.rbf_source_space,
                "rbf_neighbors": self.transfer.rbf_neighbors,
                "newton_iterations": self._newton_step_stats.get("iterations", 0),
                "newton_residual_norm": self._newton_step_stats.get("residual_norm", float("nan")),
                "newton_relative_residual": self._newton_step_stats.get("relative_residual", float("nan")),
                "newton_load_stages": self._newton_step_stats.get("load_stages", 0),
            }

            self.model.update_fields()
            if self.mms_target is not None:
                self._mms_after_update(i_step)
            surface_strain_rms = self.model.compute_surface_strain_rms()
            self.surface_strain_percent[i_step] = 100.0 * surface_strain_rms
            self.strain_increase_percentage_points[i_step] = 100.0 * (
                surface_strain_rms - self.initial_surface_strain_rms
            )
            t = self.time[i_step + 1]
            # membrane strain of the active rotation model (finite: 1/2 (F^T F - I))
            membrane_strain = self.model.membrane_strain_state(self.model.q_old)
            strain_field = project(membrane_strain, self.model.Vsig)
            stress_field = project(self.model.membrane_stress_from_strain(membrane_strain), self.model.Vsig)
            strain_values = strain_field.vector().get_local().reshape((-1, 4))
            stress_values = stress_field.vector().get_local().reshape((-1, 4))
            surface_strain_max = float(np.max(np.linalg.norm(strain_values, axis=1))) if strain_values.size else 0.0
            membrane_stress_max = float(np.max(np.linalg.norm(stress_values, axis=1))) if stress_values.size else 0.0
            self.surface_strain_max[i_step] = surface_strain_max
            self.membrane_stress_max[i_step] = membrane_stress_max
            self.model.sig.assign(stress_field)
            solid_io_start = perf_counter()
            # The mixed Reissner-Mindlin state has five components with
            # different physical units (in-plane displacement, transverse
            # displacement, and rotations). Export only physical displacement
            # as a three-component vector so XDMF/ParaView cannot interpret
            # the mixed state as a displacement field.
            # field_output_every (flat solid key): 1 = every step (default),
            # N = every N-th step and the last one, 0 = the final state only.
            # The CSV diagnostics below are written every step regardless.
            if self._write_fields_this_step(i_step):
                plate_displacement = project(
                    self.model.displacement_3d(self.model.q), self.model.Vt
                )
                plate_displacement.rename("PlateDisplacement", "")
                self.xdmf_file.write(plate_displacement, t)
                self.q_pvd << (plate_displacement, t)
                self.sig_pvd << (self.model.sig, t)
            solid_io_time = perf_counter() - solid_io_start
            self.solid_io_times[i_step] = solid_io_time

            E_elas = self.model.compute_strain_energy()
            E_kin = self.model.compute_kinetic_energy()
            self.E_damp_acc += self.model.compute_damping_increment(self.dt_value)
            E_tot = E_elas + E_kin + self.E_damp_acc
            self.energies[i_step + 1, :] = np.array([E_elas, E_kin, self.E_damp_acc, E_tot])
            self._sample_state_history(i_step + 1, t, self.energies[i_step + 1, :],
                                       surface_strain_rms, surface_strain_max, membrane_stress_max)

            try:
                vals = self.model.q(Point(self.tip_x, self.tip_y))
                self.u_tip[i_step + 1] = float(vals[2])
            except RuntimeError:
                self.u_tip[i_step + 1] = 0.0

            if i_step < self.Nsteps - 1:
                interface_disp_cur = self.transfer.get_nodal_displacements_plate(self.model.q)
                geometry_transfer_apply_start = perf_counter()
                u_le_arr, u_te_arr, _u_common_geom, _u_aero_geom = self.transfer.apply_geometry_transfer(
                    self.model.q,
                    fallback_tree=self.interface_tree,
                    fallback_vals=interface_disp_cur,
                )
                geometry_transfer_apply_time = perf_counter() - geometry_transfer_apply_start
                self.geometry_transfer_apply_times[i_step] = geometry_transfer_apply_time
                if self.enforce_chord_projection:
                    u_le_arr, u_te_arr, chord_len_cur, chord_len_ref = self.transfer.project_le_te_inextensible(
                        u_le_arr, u_te_arr, self.le_targets, self.te_targets
                    )
                    if self.DEBUG_IO and (i_step == 0 or (i_step + 1) % 20 == 0):
                        rel_ch = np.abs(chord_len_cur - chord_len_ref) / np.maximum(
                            chord_len_ref, 1.0e-14
                        )
                        print(
                            f"Chord projection step {i_step+1}: "
                            f"pre-proj rel chord err max/mean = {np.max(rel_ch):.3e}/{np.mean(rel_ch):.3e}"
                        )
                if self.enforce_span_projection:
                    u_le_arr, span_len_cur_le, span_len_ref_le = self.transfer.project_spanwise_inextensible_line(
                        u_le_arr, self.le_targets
                    )
                    u_te_arr, span_len_cur_te, span_len_ref_te = self.transfer.project_spanwise_inextensible_line(
                        u_te_arr, self.te_targets
                    )
                    if self.DEBUG_IO and (i_step == 0 or (i_step + 1) % 20 == 0):
                        if span_len_ref_le.size > 0:
                            rel_sp_le = np.abs(span_len_cur_le - span_len_ref_le) / np.maximum(
                                span_len_ref_le, 1.0e-14
                            )
                            rel_sp_te = np.abs(span_len_cur_te - span_len_ref_te) / np.maximum(
                                span_len_ref_te, 1.0e-14
                            )
                            print(
                                f"Span projection step {i_step+1}: "
                                f"LE pre-proj rel seg err max/mean = {np.max(rel_sp_le):.3e}/{np.mean(rel_sp_le):.3e}, "
                                f"TE pre-proj rel seg err max/mean = {np.max(rel_sp_te):.3e}/{np.mean(rel_sp_te):.3e}"
                            )
                u_cp_arr = (1.0 - self.eta_cp) * u_le_arr + self.eta_cp * u_te_arr
                u_cp_reference = self.transfer.sample_vector_field_at_targets(
                    self.model.q,
                    self.cp_targets,
                    fallback_tree=self.interface_tree,
                    fallback_vals=interface_disp_cur,
                )
                # Separate the error imposed by the two-edge fluid geometry
                # representation from the error introduced by the S->F map.
                # The former remains even if LE/TE values are sampled exactly
                # from the structural field.
                u_le_reference = self.transfer.sample_vector_field_at_targets(
                    self.model.q,
                    self.le_targets,
                    fallback_tree=self.interface_tree,
                    fallback_vals=interface_disp_cur,
                )
                u_te_reference = self.transfer.sample_vector_field_at_targets(
                    self.model.q,
                    self.te_targets,
                    fallback_tree=self.interface_tree,
                    fallback_vals=interface_disp_cur,
                )
                u_cp_linear_reference = (
                    (1.0 - self.eta_cp) * u_le_reference + self.eta_cp * u_te_reference
                )
                cp_geometry_error = u_cp_arr - u_cp_reference
                cp_representation_error = u_cp_linear_reference - u_cp_reference
                cp_mapping_error = u_cp_arr - u_cp_linear_reference
                cp_error_norm = np.linalg.norm(cp_geometry_error, axis=1)
                cp_representation_error_norm = np.linalg.norm(cp_representation_error, axis=1)
                cp_mapping_error_norm = np.linalg.norm(cp_mapping_error, axis=1)
                cp_reference_rms = np.sqrt(np.mean(np.sum(u_cp_reference ** 2, axis=1)))
                self.cp_geometry_rms_errors[i_step] = np.sqrt(np.mean(cp_error_norm ** 2))
                self.cp_geometry_max_errors[i_step] = np.max(cp_error_norm)
                self.cp_geometry_reference_rms[i_step] = cp_reference_rms
                self.cp_chord_representation_rms_errors[i_step] = np.sqrt(
                    np.mean(cp_representation_error_norm ** 2)
                )
                self.cp_geometry_mapping_rms_errors[i_step] = np.sqrt(
                    np.mean(cp_mapping_error_norm ** 2)
                )
                self.cp_geometry_relative_rms_errors[i_step] = self.cp_geometry_rms_errors[i_step] / max(
                    cp_reference_rms, self.epsilon_reg
                )
                for station, (coord, u_ref, u_geom, u_linear_ref, err, err_norm, rep_err, rep_err_norm, map_err, map_err_norm) in enumerate(
                    zip(
                        self.cp_targets,
                        u_cp_reference,
                        u_cp_arr,
                        u_cp_linear_reference,
                        cp_geometry_error,
                        cp_error_norm,
                        cp_representation_error,
                        cp_representation_error_norm,
                        cp_mapping_error,
                        cp_mapping_error_norm,
                    )
                ):
                    self.geometry_consistency_fp.write(
                        f"{i_step + 1} {self.time[i_step + 1]:.12e} {station} "
                        f"{coord[0]:.12e} {coord[1]:.12e} {coord[2]:.12e} "
                        f"{u_ref[0]:.12e} {u_ref[1]:.12e} {u_ref[2]:.12e} "
                        f"{u_geom[0]:.12e} {u_geom[1]:.12e} {u_geom[2]:.12e} "
                        f"{u_linear_ref[0]:.12e} {u_linear_ref[1]:.12e} {u_linear_ref[2]:.12e} "
                        f"{err[0]:.12e} {err[1]:.12e} {err[2]:.12e} {err_norm:.12e} "
                        f"{rep_err[0]:.12e} {rep_err[1]:.12e} {rep_err[2]:.12e} {rep_err_norm:.12e} "
                        f"{map_err[0]:.12e} {map_err[1]:.12e} {map_err[2]:.12e} {map_err_norm:.12e}\n"
                    )
                self.geometry_consistency_fp.flush()
                zero_rot = np.zeros_like(u_cp_arr)
                (
                    geometry_residual,
                    geometry_reference_norm,
                    geometry_relative_error,
                ) = residual_metrics(u_cp_arr, self.prev_geometry_sent, self.epsilon_reg)
                self.geometry_residuals[i_step] = geometry_residual
                self.geometry_reference_norms[i_step] = geometry_reference_norm
                self.geometry_relative_errors[i_step] = geometry_relative_error
                self.prev_geometry_sent = u_cp_arr.copy()

                if self.DEBUG_IO and (i_step == 0 or (i_step + 1) % 20 == 0):
                    print(
                        f"SEND step {i_step + 1} first LE/TE = {u_le_arr[0, :].tolist()} / {u_te_arr[0, :].tolist()}"
                    )
                    print(
                        f"SEND step {i_step + 1} last  LE/TE = {u_le_arr[-1, :].tolist()} / {u_te_arr[-1, :].tolist()}"
                    )

                solid_step_time = perf_counter() - step_start
                self.step_walltime[i_step] = solid_step_time
                # F12: everything measured in solid step k travels in the step-k
                # diagnostic, so the coupler writes it in row k (the geometry
                # message is only read at the start of row k+1).
                force_transfer_msg.update({
                    "geometry_transfer_apply_time": geometry_transfer_apply_time,
                    "solid_solve_time": solid_solve_time,
                    "solid_io_time": solid_io_time,
                    "solid_step_time": solid_step_time,
                    "cp_geometry_rms_error": self.cp_geometry_rms_errors[i_step],
                    "cp_geometry_max_error": self.cp_geometry_max_errors[i_step],
                    "cp_geometry_relative_rms_error": self.cp_geometry_relative_rms_errors[i_step],
                    "cp_geometry_reference_rms": self.cp_geometry_reference_rms[i_step],
                    "cp_chord_representation_rms_error": self.cp_chord_representation_rms_errors[i_step],
                    "cp_geometry_mapping_rms_error": self.cp_geometry_mapping_rms_errors[i_step],
                })
                self.sock.sendall((json.dumps(force_transfer_msg) + "\n").encode())
                msg_geo = json.dumps(
                    {
                        "step": i_step + 1,
                        "solid_time_s": float(self.time[i_step + 1]),
                        "dt": self.dt_value,
                        "ttot": self.T,
                        "nsteps": self.Nsteps,
                        "n_span": len(self.eta_span_comm),
                        "n_chord": 1,
                        "indexing": "span-major",
                        "eta_span": self.eta_span_comm.tolist(),
                        "eta_chord": self.eta_cp_comm.tolist(),
                        "geometry": u_cp_arr.tolist(),
                        "geometry_le": u_le_arr.tolist(),
                        "geometry_te": u_te_arr.tolist(),
                        "geometry_cp_absolute": (self.transfer.cp_targets + u_cp_arr).tolist(),
                        "geometry_le_absolute": (self.transfer.le_targets + u_le_arr).tolist(),
                        "geometry_te_absolute": (self.transfer.te_targets + u_te_arr).tolist(),
                        "rotation": zero_rot.tolist(),
                        "rotation_le": zero_rot.tolist(),
                        "rotation_te": zero_rot.tolist(),
                        "geometry_residual": geometry_residual,
                        "geometry_reference_norm": geometry_reference_norm,
                        "geometry_relative_error": geometry_relative_error,
                        "geometry_transfer_apply_time": geometry_transfer_apply_time,
                        "cp_geometry_rms_error": self.cp_geometry_rms_errors[i_step],
                        "cp_geometry_max_error": self.cp_geometry_max_errors[i_step],
                        "cp_geometry_relative_rms_error": self.cp_geometry_relative_rms_errors[i_step],
                        "cp_geometry_reference_rms": self.cp_geometry_reference_rms[i_step],
                        "cp_chord_representation_rms_error": self.cp_chord_representation_rms_errors[i_step],
                        "cp_geometry_mapping_rms_error": self.cp_geometry_mapping_rms_errors[i_step],
                        "surface_strain_percent": self.surface_strain_percent[i_step],
                        "strain_increase_percentage_points": self.strain_increase_percentage_points[i_step],
                        "solid_solve_time": solid_solve_time,
                        "solid_io_time": solid_io_time,
                        "solid_step_time": solid_step_time,
                    }
                )
                self.sock.sendall((msg_geo + "\n").encode())
                print(f"Solid step {i_step + 1}/{self.Nsteps}: geometry sent.")
            else:
                solid_step_time = perf_counter() - step_start
                self.step_walltime[i_step] = solid_step_time
                force_transfer_msg.update({
                    "solid_solve_time": solid_solve_time,
                    "solid_io_time": solid_io_time,
                    "solid_step_time": solid_step_time,
                })
                self.sock.sendall((json.dumps(force_transfer_msg) + "\n").encode())

        self._finalize()

    def _finalize(self):
        if self.mms_target is not None:
            self.mms_history.close()
        self.geometry_consistency_fp.close()
        self.state_history_fp.close()
        self.sock_file.close()
        self.sock.close()
        print("Solid solver finished.")
        print(f"Solid field outputs: {self.xdmf_path}")
        print(f"Solid VTK outputs: {self.q_pvd_path}, {self.sig_pvd_path}, {self.mesh_pvd_path}")
        print(f"CP geometry consistency data: {self.geometry_consistency_path}")
        print(f"Structural state history: {self.state_history_path}")

        diag_csv = os.path.join(
            self.out_dir,
            cfg_get(self.solid_config, "diag_csv_filename", default="solid_v18_diagnostics.csv"),
        )
        with open(diag_csv, "w") as fp:
            fp.write(
                "step,time,u_tip,E_elas,E_kin,E_damp,E_tot,interface_work_solid_J,"
                "interface_work_solid_applied_load_J,external_work_cumulative_J,energy_balance_residual_J,"
                "force_transfer_residual_norm,force_transfer_relative_error,"
                "moment_transfer_residual_norm,moment_transfer_relative_error,"
                "cp_geometry_rms_error,cp_geometry_max_error,cp_geometry_relative_rms_error,"
                "cp_geometry_reference_rms,cp_chord_representation_rms_error,cp_geometry_mapping_rms_error,"
                "force_increment,force_reference_norm,force_relative_increment,"
                "force_transfer_apply_time,"
                "geometry_increment,geometry_reference_norm,geometry_relative_increment,geometry_transfer_apply_time,"
                "surface_strain_percent,strain_increase_percentage_points,"
                "solid_solve_time,solid_io_time,step_walltime,surface_strain_max,membrane_stress_max_N_per_m,"
                "newton_iterations,newton_residual_norm,newton_relative_residual,newton_load_stages,"
                "force_transfer_mode,displacement_transfer_mode,moment_origin_x_m,moment_origin_y_m,moment_origin_z_m\n"
            )
            # E_tot = E_elas + E_kin + dissipated energy is not conserved: it
            # grows by the work of the aerodynamic load. The balance residual
            # E_tot(t) - E_tot(0) - W_ext(t) is the quantity that should stay
            # small (audit F34).
            w_ext_cum = np.nancumsum(self.interface_work_solid_applied)
            for k_idx in range(self.Nsteps):
                balance = (self.energies[k_idx + 1, 3] - self.energies[0, 3]) - w_ext_cum[k_idx]
                fp.write(
                    f"{k_idx + 1},"
                    f"{self.time[k_idx + 1]:.12e},"
                    f"{self.u_tip[k_idx + 1]:.12e},"
                    f"{self.energies[k_idx + 1, 0]:.12e},"
                    f"{self.energies[k_idx + 1, 1]:.12e},"
                    f"{self.energies[k_idx + 1, 2]:.12e},"
                    f"{self.energies[k_idx + 1, 3]:.12e},"
                    f"{self.interface_work_solid[k_idx]:.12e},"
                    f"{self.interface_work_solid_applied[k_idx]:.12e},"
                    f"{w_ext_cum[k_idx]:.12e},{balance:.12e},"
                    f"{self.force_transfer_residual_norms[k_idx]:.12e},"
                    f"{self.force_transfer_relative_errors[k_idx]:.12e},"
                    f"{self.moment_transfer_residual_norms[k_idx]:.12e},"
                    f"{self.moment_transfer_relative_errors[k_idx]:.12e},"
                    f"{self.cp_geometry_rms_errors[k_idx]:.12e},"
                    f"{self.cp_geometry_max_errors[k_idx]:.12e},"
                    f"{self.cp_geometry_relative_rms_errors[k_idx]:.12e},"
                    f"{self.cp_geometry_reference_rms[k_idx]:.12e},"
                    f"{self.cp_chord_representation_rms_errors[k_idx]:.12e},"
                    f"{self.cp_geometry_mapping_rms_errors[k_idx]:.12e},"
                    f"{self.force_residuals[k_idx]:.12e},"
                    f"{self.force_reference_norms[k_idx]:.12e},"
                    f"{self.force_relative_errors[k_idx]:.12e},"
                    f"{self.force_transfer_apply_times[k_idx]:.12e},"
                    f"{self.geometry_residuals[k_idx]:.12e},"
                    f"{self.geometry_reference_norms[k_idx]:.12e},"
                    f"{self.geometry_relative_errors[k_idx]:.12e},"
                    f"{self.geometry_transfer_apply_times[k_idx]:.12e},"
                    f"{self.surface_strain_percent[k_idx]:.12e},"
                    f"{self.strain_increase_percentage_points[k_idx]:.12e},"
                    f"{self.solid_solve_times[k_idx]:.12e},"
                    f"{self.solid_io_times[k_idx]:.12e},"
                    f"{self.step_walltime[k_idx]:.12e},"
                    f"{self.surface_strain_max[k_idx]:.12e},"
                    f"{self.membrane_stress_max[k_idx]:.12e},"
                    f"{self.newton_iterations[k_idx]},"
                    f"{self.newton_residual_norm[k_idx]:.12e},"
                    f"{self.newton_relative_residual[k_idx]:.12e},"
                    f"{self.newton_load_stages[k_idx]},"
                    f"{self.force_transfer_mode},{self.displacement_transfer_mode},"
                    f"{self.moment_origin_m[0]:.12e},{self.moment_origin_m[1]:.12e},"
                    f"{self.moment_origin_m[2]:.12e}\n"
                )


def main():
    parser=argparse.ArgumentParser(description="Solid solver for coupled FSI simulation")
    default_config_path=os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "config")
    parser.add_argument("--config_path",type=str,default=default_config_path)
    parser.add_argument("--config-dir", dest="config_path", default=default_config_path)
    parser.add_argument("--mms-manifest", type=str, default=None,
                        help="verification/mms_2 coupled MMS manifest (verification only)")
    parser.add_argument("--mms-output", type=str, default=None)
    args = parser.parse_args()
    solver = StructuralSolver(args.config_path, args.mms_manifest, args.mms_output)
    solver.run()
if __name__ == "__main__":
    main()

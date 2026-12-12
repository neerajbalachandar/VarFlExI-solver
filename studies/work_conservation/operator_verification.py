#!/usr/bin/env python3
"""Offline verification of interface work conservation WITHOUT a transpose relation.

The structure receives f_s = T_F F (production ``CouplingTransfer`` force
operator); the fluid moves its force-application points x_a (bound-vortex
segment midpoints, eta = 1/4) by dx = G dq, where G is NOT T_F^T but

    G = (AB-midpoint average) o (eta_bv blend of LE/TE nodes)
        o (stations_to_nodes, fluid/src/geom_update.jl) o (LE/TE station operator)

with the station operator the production 1-D CRM edge average or the RBF
interpolant. The interface work defect per displacement increment is

    D = dW_f - dW_s = F . (G dq) - (T_F F) . dq = F^T (G - T_F^T) dq.

THEORY.md proves D = 0 for every rigid dq when T_F conserves force and moment
about x_a and G reproduces rigid motions (Theorem 1), and |D| = O(h^2) for
smooth deformations linear in the chordwise coordinate when T_F^T and G both
reproduce affine fields at x_a and the weights have vanishing mixed moment
(Theorem 2). This script measures it on the production operators:

* force maps  : crm (plain), mc_crm (moment-constrained, production default),
                mc_crm_mixed (MC-CRM + zero mixed moment, opt-in key
                crm_mixed_moment_constraint),
                rbf (F15: conservative transpose of the Wendland-C2 interpolant),
                line_mccrm (consistent line load on the bound-vortex segment,
                P2 trace DOFs; coupling/utils/line_transfer.py),
                line_mccrm_p1 (the same line integral of the CG1 basis,
                vertex DOFs only: diagnostic);
                the retired Shepard filter is no longer evaluated;
* geometry    : crm, rbf (separate operators, production), transpose (T_F^T,
                the van Schie et al. 2023 construction);
* modes       : 3 translations, 3 infinitesimal rotations, affine, bending,
                twist about the bound vortex, chordwise camber, the MMS plate
                target (verification/mms_2/target.py), random smooth;
* forces      : elliptic lift and random panel forces;
* meshes      : n_span in LEVELS, matched (ny = 2 n_span) and non-matching solid
                meshes.

The fluid part of G is a Python replica; ``--julia-check`` (default on) applies
one displacement through the production Julia code on a FLOWVLM wing
(fluid_geometry_check.jl) and records the maximum difference.

Outputs (results/operator/): metrics.csv (one row per level x mesh x force op x
geometry op x mode x force), wrench.csv (e_F, e_M, moment residual components),
stencil_moments.csv (moments of the transpose stencils), operators.csv
(self-checks against the production apply_* methods, MC-CRM statistics,
setup times), replica_check.json (Python vs Julia fluid geometry), run_info.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / "solid", ROOT, ROOT / "verification" / "mms_2"):
    sys.path.insert(0, str(p))

BASELINE = ROOT / "studies" / "common" / "baseline"
LEVELS = [10, 20, 40, 80, 160]
# Solid mesh (nx chordwise, ny spanwise) per family. "matched": every panel edge
# is a mesh line (ny = 2 n_span), cells near-isotropic. "nonmatching": panel
# edges cut cells (ny/n_span = 2.37...) and nx is offset by one.
FAMILIES = {
    "matched": lambda n: (max(4, n // 4), 2 * n),
    "nonmatching": lambda n: (max(4, n // 4) + 1, int(round(2.37 * n))),
    # The Table 3 plate (50 x 150) under the Table 3 n_span = 80 (ny/n_span = 1.875).
    "baseline": lambda n: (50, 150),
}
FAMILY_LEVELS = {"baseline": [80]}
FORCE_OPS = ["crm", "mc_crm", "mc_crm_mixed", "rbf", "rbf_p2", "line_mccrm", "line_mccrm_p1"]
GEOM_OPS = ["crm", "rbf", "rbf_p2", "trace", "transpose"]
RIGID_MODES = ["tx", "ty", "tz", "rx", "ry", "rz"]
DEFORM_MODES = ["affine", "bending", "twist_mid", "twist_bv", "camber", "mms_target", "random_smooth"]
# Finite-rotation displacement fields (studies/TODO.md Sec. 2.3): rigid rotations of
# 0.5 rad (u = (Q - I) X, affine, so Proposition 1 applies verbatim) and a spanwise
# roll into a circular arc with a 1 rad tip rotation (u = phi(X) - X).
FINITE_MODES = ["frot_x", "frot_y", "frot_z", "f_roll"]
FINITE_ANGLE = 0.5
MODES = RIGID_MODES + DEFORM_MODES + FINITE_MODES
FORCES = ["elliptic", "random"]
TWIST_BETA_PRIME = {}  # filled by make_modes
TRANSLATION = 1.0e-2   # m
ROTATION = 1.0e-2      # rad (infinitesimal: linearised rotation field)


def load_baseline():
    out = {}
    for k in ("solid", "fluid", "coupling"):
        out[k] = yaml.safe_load((BASELINE / f"{k}_params.yaml").read_text())
    return out


# ----------------------------------------------------------------------------
# Fluid geometry pipeline (replica of fluid/src/geom_receiver.jl + geom_update.jl)
# ----------------------------------------------------------------------------
def stations_to_nodes_matrix(y_st, y_nodes):
    """S (m+1 x m): linear interpolation between stations, linear extrapolation
    with the end intervals (geom_update.jl ``stations_to_nodes``)."""
    m = len(y_st)
    S = np.zeros((len(y_nodes), m))
    if m == 1:
        S[:, 0] = 1.0
        return S
    for k, y in enumerate(y_nodes):
        j = int(np.searchsorted(y_st, y, side="right")) - 1   # y_st[j] <= y (Julia searchsortedlast)
        j = min(max(j, 0), m - 2)
        w = (y - y_st[j]) / (y_st[j + 1] - y_st[j])
        S[k, j] += 1.0 - w
        S[k, j + 1] += w
    return S


def fluid_force_point_map(n_span, span, eta_bv):
    """Return (B_le, B_te): dx_a = B_le u_le + B_te u_te for the AB midpoints."""
    y_nodes = np.linspace(0.0, span, n_span + 1)          # FLOWVLM addchord, r = 1
    y_st = 0.5 * (y_nodes[:-1] + y_nodes[1:])              # control-point stations (_ym)
    S = stations_to_nodes_matrix(y_st, y_nodes)
    Avg = np.zeros((n_span, n_span + 1))
    Avg[np.arange(n_span), np.arange(n_span)] = 0.5
    Avg[np.arange(n_span), np.arange(n_span) + 1] = 0.5
    M = Avg @ S
    return (1.0 - eta_bv) * M, eta_bv * M, y_st, y_nodes


# ----------------------------------------------------------------------------
# One refinement level: production operators as matrices
# ----------------------------------------------------------------------------
# The rbf_p2 operator (Wendland RBF on the P2 trace, ~4x the CG1 vertices, fixed physical radius)
# needs a sparse LU whose fill-in grows steeply with refinement: the matched n_span = 160 level
# (51 921 trace nodes) takes ~8 min, the non-matching one (62 997) exhausts 62 GB of memory. Levels
# whose P2 trace exceeds this many nodes skip rbf_p2 (recorded in operators.csv: rbf_p2_skipped).
RBF_P2_MAX_NODES = 55000


class Level:
    def __init__(self, n_span, family, base, rbf_p2_max_nodes=RBF_P2_MAX_NODES):
        from dolfin import Constant
        from utils import ReissnerMindlinModel, SolidDomain
        from coupling.utils.coupling_transfer import CouplingTransfer

        s, fl, cp = base["solid"], base["fluid"], base["coupling"]
        self.n = n_span
        self.family = family
        self.nx, self.ny = FAMILIES[family](n_span)
        self.span = float(s["span"])
        self.chord = float(s["root_chord"])
        if abs(float(s["tip_chord"]) - self.chord) > 1e-14 or float(s.get("leading_edge_sweep", 0.0)) != 0.0:
            raise ValueError("the replica assumes the rectangular, unswept baseline planform")
        self.eta_cp = float(fl["eta_cp"])
        self.eta_bv = float(fl["eta_bv"])
        self.eta_force = float(fl["eta_force"])
        timings = {}
        t0 = time.perf_counter()
        dom = SolidDomain(span=self.span, root_chord=self.chord, tip_chord=float(s["tip_chord"]),
                          thickness_ratio=float(s["thickness_ratio"]), leading_edge_sweep=0.0,
                          nx=self.nx, ny=self.ny, n_span_comm=n_span, span_sampling_mode="midpoint")
        model = ReissnerMindlinModel(domain=dom, E=float(s["E"]), nu=float(s["nu"]), rho_s=float(s["rho_s"]),
                                     eta_m=0.0, eta_k=0.0, kappa_shear=float(s["kappa_shear"]),
                                     dt=Constant(1e-3))
        common = dict(domain=dom, model=model, eta_span_comm=dom.eta_span_comm, eta_cp=self.eta_cp,
                      eta_force=self.eta_force, rbf_radius=float(cp["rbf_radius"]),
                      rbf_neighbors=int(cp["rbf_neighbors"]), max_abs_force_component=None)
        t0 = time.perf_counter()
        tr_crm = CouplingTransfer(force_transfer_mode="crm", displacement_transfer_mode="crm",
                                  crm_moment_conservative=True, **common)
        timings["crm_operators_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        tr_rbf = CouplingTransfer(force_transfer_mode="rbf", displacement_transfer_mode="rbf",
                                  crm_moment_conservative=False, **common)
        timings["rbf_operators_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        # Wendland-C2 RBF with source points on the P2 trace (rbf_source_space: p2_trace, TODO 1.5)
        self.n_p2_trace = (2 * self.nx + 1) * (2 * self.ny + 1)
        self.rbf_p2_skipped = self.n_p2_trace > rbf_p2_max_nodes
        tr_rbf2 = None
        if not self.rbf_p2_skipped:
            tr_rbf2 = CouplingTransfer(force_transfer_mode="rbf", displacement_transfer_mode="rbf",
                                       crm_moment_conservative=False, rbf_source_space="p2_trace", **common)
            timings["rbf_p2_operators_s"] = time.perf_counter() - t0
        else:
            print(f"  rbf_p2 skipped: {self.n_p2_trace} P2 trace nodes > {rbf_p2_max_nodes}", flush=True)
        self.tr_rbf2 = tr_rbf2
        t0 = time.perf_counter()
        tr_line = CouplingTransfer(force_transfer_mode="line_mccrm", displacement_transfer_mode="trace",
                                   crm_moment_conservative=False, line_trace_degree=2, **common)
        timings["line_mccrm_operator_s"] = tr_line.line_setup_time
        tr_line1 = CouplingTransfer(force_transfer_mode="line_mccrm", displacement_transfer_mode="crm",
                                    crm_moment_conservative=False, line_trace_degree=1, **common)
        timings["line_mccrm_p1_operator_s"] = tr_line1.line_setup_time
        self.tr_crm, self.tr_rbf, self.tr_line, self.tr_line1 = tr_crm, tr_rbf, tr_line, tr_line1
        self.timings = timings
        self.line_stats = tr_line.line_operator.stats

        X = tr_crm.interface_coords[:, :2]
        if not np.array_equal(X, tr_crm.crm_backend.force_dof_coords):
            raise RuntimeError("CRM force vector ordering differs from the interface node ordering")
        self.X = np.column_stack((X, np.zeros(len(X))))
        self.N = len(X)
        self.xa = tr_crm.force_targets.copy()            # (n, 3), z = 0
        A = tr_crm.crm_panel_areas
        # Opt-in MC-CRM with the 4th (mixed-moment) constraint, production builder.
        t0 = time.perf_counter()
        C_mix, self.mix_stats = tr_crm.crm_backend.build_moment_constrained_operator(
            tr_crm.crm_plain_transfer_matrix, A, tr_crm.force_targets[:, :2],
            tr_crm.crm_backend.force_dof_coords, mixed_moment_constraint=True)
        timings["mc_crm_mixed_s"] = time.perf_counter() - t0
        # Scalar force maps T (N x n): nodal force = T @ F (componentwise).
        self.T = {
            "crm": tr_crm.crm_plain_transfer_matrix / A[None, :],
            "mc_crm": tr_crm.crm_transfer_matrix / A[None, :],
            "mc_crm_mixed": C_mix / A[None, :],
            "rbf": tr_rbf.rbf_backend.H.T.copy(),
            "line_mccrm": tr_line.line_operator.W.toarray(),
            "line_mccrm_p1": tr_line1.line_operator.W.toarray(),
        }
        if tr_rbf2 is not None:
            self.T["rbf_p2"] = tr_rbf2.rbf_backend.H.T.copy()
        # Solid points of each load map: CG1 vertices, or the P2 trace (vertices +
        # edge midpoints) for line_mccrm. Modes are sampled at these points, i.e.
        # dq is the nodal vector of the P2 interpolant restricted to the trace.
        X2 = tr_line.load_coords
        self.P = {k: self.X for k in self.T}
        self.P["line_mccrm"] = np.column_stack((X2, np.zeros(len(X2))))
        if tr_rbf2 is not None:
            X2r = tr_rbf2.load_coords
            self.P["rbf_p2"] = np.column_stack((X2r, np.zeros(len(X2r))))
        self.mc_stats = tr_crm.crm_moment_operator_stats
        # Station maps (n x N) for the LE/TE geometry.
        n = n_span
        self.Gst = {
            "crm": ((tr_crm.geometry_crm_le / tr_crm.geometry_crm_le_lengths[None, :]).T,
                    (tr_crm.geometry_crm_te / tr_crm.geometry_crm_te_lengths[None, :]).T),
            "rbf": (tr_rbf.geometry_rbf_H[:n, :], tr_rbf.geometry_rbf_H[n:, :]),
            # exact P2 evaluation at the stations, acting on the P2 trace values
            "trace": (tr_line.geometry_trace.E[:n, :].toarray(), tr_line.geometry_trace.E[n:, :].toarray()),
        }
        if tr_rbf2 is not None:
            self.Gst["rbf_p2"] = (tr_rbf2.geometry_rbf_H[:n, :], tr_rbf2.geometry_rbf_H[n:, :])
        if not np.allclose(tr_line.geometry_trace.coords, tr_line.load_coords):
            raise RuntimeError("trace geometry and line-load trace orderings differ")
        B_le, B_te, self.y_st, self.y_nodes = fluid_force_point_map(n, self.span, self.eta_bv)
        self.B_le, self.B_te = B_le, B_te
        self.G = {k: B_le @ le + B_te @ te for k, (le, te) in self.Gst.items()}
        # source points of each geometry map (CG1 vertices, or the P2 trace)
        self.Gsrc = {"crm": self.X, "rbf": self.X, "trace": self.P["line_mccrm"]}
        if tr_rbf2 is not None:
            self.Gsrc["rbf_p2"] = self.P["rbf_p2"]
        self.rbf_radius_used = tr_rbf.rbf_radius
        self.selfcheck = self._selfcheck()

    def _selfcheck(self, seed=7):
        """Matrices extracted above == the production apply_* methods."""
        rng = np.random.default_rng(seed)
        F = rng.standard_normal((self.n, 3))
        dq = rng.standard_normal((self.N, 3))
        out = {}
        _, f1 = self.tr_crm.apply_force_transfer(F)
        out["force_mc_crm"] = float(np.max(np.abs(f1 - self.T["mc_crm"] @ F)))
        _, f2 = self.tr_rbf.apply_force_transfer(F)
        out["force_rbf"] = float(np.max(np.abs(f2 - self.T["rbf"] @ F)))
        _, f3 = self.tr_line.apply_force_transfer(F)
        out["force_line_mccrm"] = float(np.max(np.abs(f3 - self.T["line_mccrm"] @ F)))
        le, te, _, _ = self.tr_crm.apply_geometry_transfer(None, fallback_tree=None, fallback_vals=dq)
        out["geometry_crm"] = float(max(np.abs(le - self.Gst["crm"][0] @ dq).max(),
                                        np.abs(te - self.Gst["crm"][1] @ dq).max()))
        le, te, _, _ = self.tr_rbf.apply_geometry_transfer(None, fallback_tree=None, fallback_vals=dq)
        out["geometry_rbf"] = float(max(np.abs(le - self.Gst["rbf"][0] @ dq).max(),
                                        np.abs(te - self.Gst["rbf"][1] @ dq).max()))
        if self.tr_rbf2 is not None:
            _, f4 = self.tr_rbf2.apply_force_transfer(F)
            out["force_rbf_p2"] = float(np.max(np.abs(f4 - self.T["rbf_p2"] @ F)))
            dq3 = rng.standard_normal((self.P["rbf_p2"].shape[0], 3))
            le, te, _, _ = self.tr_rbf2.apply_geometry_transfer(None, fallback_tree=None, fallback_vals=dq3)
            out["geometry_rbf_p2"] = float(max(np.abs(le - self.Gst["rbf_p2"][0] @ dq3).max(),
                                               np.abs(te - self.Gst["rbf_p2"][1] @ dq3).max()))
        dq2 = rng.standard_normal((self.P["line_mccrm"].shape[0], 3))
        le, te, _, _ = self.tr_line.apply_geometry_transfer(None, fallback_tree=None, fallback_vals=dq2)
        out["geometry_trace"] = float(max(np.abs(le - self.Gst["trace"][0] @ dq2).max(),
                                          np.abs(te - self.Gst["trace"][1] @ dq2).max()))
        # The old per-step metric (adjoint identity), for the record.
        out["operator_adjointness_mc_crm"] = float(self._adjoint(self.tr_crm, rng))
        out["operator_adjointness_rbf"] = float(self._adjoint(self.tr_rbf, rng))
        return out

    def _adjoint(self, tr, rng):
        du = rng.standard_normal((self.N, 3))
        F = rng.standard_normal((self.n, 3))
        _, nodal = tr.apply_force_transfer(F)
        wf = float(np.sum(tr.cp_displacements_for_force_work(du) * F))
        ws = float(np.sum(du * nodal))
        return abs(wf - ws) / max(abs(wf), abs(ws))


# ----------------------------------------------------------------------------
# Displacement modes and forces
# ----------------------------------------------------------------------------
def make_modes(span, chord, eta_force, seed=11):
    # Rotation centre: the global origin (root leading edge), the reference of
    # the paper's moment residual, Eq. (49). (About the root quarter chord a
    # pitch rotation would not move the force points at all.)
    x0 = np.zeros(3)
    rng = np.random.default_rng(seed)
    A_aff = rng.standard_normal((3, 2)) * 1e-2
    b_aff = rng.standard_normal(3) * 1e-2
    rs = np.random.default_rng(seed + 1)
    waves = [(rs.uniform(0.5, 2.5), rs.uniform(0.0, 1.5), rs.uniform(0, 2 * np.pi), rs.uniform(0, 2 * np.pi),
              rs.standard_normal(3) * 1e-2) for _ in range(5)]
    from target import MMSTarget, load_config
    T = MMSTarget.from_config(load_config(ROOT / "verification" / "mms_2" / "mms_config.yaml"), config_dir=BASELINE)
    S_load = float(T.S(0.02))

    def rigid(c=np.zeros(3), th=np.zeros(3)):
        def f(P):
            return c[None, :] + np.cross(th[None, :], P - x0[None, :])
        return f, th

    modes = {}
    for k, i in (("tx", 0), ("ty", 1), ("tz", 2)):
        c = np.zeros(3); c[i] = TRANSLATION
        modes[k] = rigid(c=c)
    for k, i in (("rx", 0), ("ry", 1), ("rz", 2)):
        th = np.zeros(3); th[i] = ROTATION
        modes[k] = rigid(th=th)

    def z3(w):
        return np.column_stack((0.0 * w, 0.0 * w, w))

    modes["affine"] = (lambda P: b_aff[None, :] + (P[:, :2] - x0[None, :2]) @ A_aff.T, None)
    modes["bending"] = (lambda P: z3(0.05 * ((P[:, 1] / span) ** 2 - (P[:, 1] / span) ** 3 / 3.0)), None)
    modes["twist_mid"] = (lambda P: z3(-(P[:, 0] - 0.5 * chord) * 0.05 * np.sin(0.5 * np.pi * P[:, 1] / span)), None)
    modes["twist_bv"] = (lambda P: z3(-(P[:, 0] - eta_force * chord) * 0.05 * np.sin(0.5 * np.pi * P[:, 1] / span)), None)
    # beta'(y) of the twist fields w = alpha(y) + beta(y)(x - x0), beta = -0.05 sin(pi y / 2b)
    TWIST_BETA_PRIME["twist_mid"] = TWIST_BETA_PRIME["twist_bv"] = (
        lambda y: -0.05 * (0.5 * np.pi / span) * np.cos(0.5 * np.pi * y / span))
    modes["camber"] = (lambda P: z3(0.004 * 4.0 * (P[:, 0] / chord) * (1.0 - P[:, 0] / chord) * (P[:, 1] / span) ** 2), None)

    def mms(P):
        sh = T.plate_shape(P[:, 0], P[:, 1])
        return np.column_stack((sh[0], sh[1], sh[2])) * S_load
    modes["mms_target"] = (mms, None)

    def rnd(P):
        s, xi = P[:, 1] / span, P[:, 0] / chord
        out = np.zeros((len(P), 3))
        for ks, kx, ps, px, amp in waves:
            out += amp[None, :] * (np.sin(np.pi * ks * s + ps) * np.cos(np.pi * kx * xi + px))[:, None]
        return out
    modes["random_smooth"] = (rnd, None)

    sys.path.insert(0, str(ROOT / "solid"))
    from utils.finite_rotation import expm_so3
    for k, ax in (("frot_x", [1.0, 0, 0]), ("frot_y", [0, 1.0, 0]), ("frot_z", [0, 0, 1.0])):
        A = expm_so3(FINITE_ANGLE * np.asarray(ax)) - np.eye(3)
        modes[k] = ((lambda P, A=A: (P - x0[None, :]) @ A.T), None)
    Rr = span / 1.0      # arc radius: tip rotation span / R = 1 rad

    def roll(P):
        y = P[:, 1]
        return np.column_stack((0.0 * y, Rr * np.sin(y / Rr) - y, Rr * (1.0 - np.cos(y / Rr))))
    modes["f_roll"] = (roll, None)
    return modes, x0


def make_forces(xa, span, seed=5):
    s = xa[:, 1] / span
    n = len(xa)
    ell = np.sqrt(np.clip(1.0 - s ** 2, 0.0, None)) * (span / n)
    rng = np.random.default_rng(seed)
    return {"elliptic": np.column_stack((0.05 * ell, 0.0 * ell, ell)),
            "random": rng.standard_normal((n, 3))}


def wrench(points, forces, origin):
    return forces.sum(axis=0), np.cross(points - origin[None, :], forces).sum(axis=0)


def rms_norm(v):
    return float(np.sqrt(np.mean(np.sum(v * v, axis=1))))


def panel_scale(mf, level):
    """U_a = max(|du|) over the LE point, TE point and x_a of panel a: the
    displacement scale of the panel, independent of where x_a sits on the chord."""
    le = level.xa.copy(); le[:, 0] = 0.0
    te = level.xa.copy(); te[:, 0] = level.chord
    return np.max(np.column_stack([np.linalg.norm(mf(p), axis=1) for p in (le, te, level.xa)]), axis=1)


def stencil_moments(level: Level):
    """Moments of the transpose stencils w_a = T[:, a] about x_a (THEORY.md, Lemma 1 /
    Theorem 2): partition of unity, first-moment residual, mixed moment mu_a,
    and second moments, normalised by the panel width h and chord c."""
    out = []
    h, c = level.span / level.n, level.chord
    for top, T in level.T.items():
        dx = level.P[top][:, 0:1] - level.xa[None, :, 0]
        dy = level.P[top][:, 1:2] - level.xa[None, :, 1]
        out.append({
            "n_span": level.n, "family": level.family, "force_op": top,
            "max_partition_of_unity_error": float(np.max(np.abs(T.sum(axis=0) - 1.0))),
            "max_first_moment_residual_m": float(max(np.max(np.abs((T * dx).sum(axis=0))),
                                                     np.max(np.abs((T * dy).sum(axis=0))))),
            "max_mixed_moment_over_ch": float(np.max(np.abs((T * dx * dy).sum(axis=0)))) / (c * h),
            "max_abs_weight_sum": float(np.max(np.abs(T).sum(axis=0))),
            "max_second_moment_y_over_h2": float(np.max((np.abs(T) * dy ** 2).sum(axis=0))) / h ** 2,
            "max_second_moment_x_over_c2": float(np.max((np.abs(T) * dx ** 2).sum(axis=0))) / c ** 2,
            "min_weight": float(T.min()),
            "negative_weight_fraction": float(np.mean(T[np.abs(T) > 1e-14] < 0.0)),
            "median_support_size": float(np.median((np.abs(T) > 1e-14).sum(axis=0))),
        })
    return out


def mixed_moments(level: Level, top, T, gop):
    """mu_a = sum w (x - x_a)(y - y_a) of the load stencil and of the geometry stencil."""
    Xs = level.P[top]
    xi = Xs[:, 0:1] - level.xa[None, :, 0]
    et = Xs[:, 1:2] - level.xa[None, :, 1]
    mu_w = (T * xi * et).sum(axis=0)
    if gop == "transpose":
        mu_g = mu_w
    else:
        Gm = level.G[gop]
        xg = level.Gsrc[gop][:, 0][None, :] - level.xa[:, 0:1]
        yg = level.Gsrc[gop][:, 1][None, :] - level.xa[:, 1:2]
        mu_g = (Gm * xg * yg).sum(axis=1)
    return mu_w, mu_g


def evaluate(level: Level, modes, x0, forces):
    rows, wrows = [], []
    for fname, F in forces.items():
        for top, T in level.T.items():
            f = T @ F
            Xs = level.P[top]
            Ff, Mf = wrench(level.xa, F, x0)
            Fs, Ms = wrench(Xs, f, x0)
            rM = Ms - Mf
            Mf0 = np.cross(level.xa, F).sum(axis=0)
            Ms0 = np.cross(Xs, f).sum(axis=0)
            Fz = abs(Ff[2]) if abs(Ff[2]) > 0 else np.linalg.norm(Ff)
            wrows.append({
                "n_span": level.n, "family": level.family, "force_op": top, "force": fname,
                "e_F": float(np.linalg.norm(Fs - Ff) / np.linalg.norm(Ff)),
                # paper Eq. (49): moment about the global origin, normalised by |M_f|
                "e_M": float(np.linalg.norm(Ms0 - Mf0) / np.linalg.norm(Mf0)),
                "r_Mx_Nm": rM[0], "r_My_Nm": rM[1], "r_Mz_Nm": rM[2],
                # F46: pitching residual about the root quarter chord, chord-normalised
                "e_My_chord": float(abs(rM[1]) / (Fz * level.chord)),
            })
            for gop in GEOM_OPS:
                if gop != "transpose" and gop not in level.G:
                    continue                       # rbf_p2 skipped at this level
                for mname, (mf, theta) in modes.items():
                    dq = mf(Xs)                    # displacement on the load trace
                    du_a = mf(level.xa)
                    Tt_dq = T.T @ dq
                    # G acts on the CG1 vertex values (production geometry path).
                    dx = Tt_dq if gop == "transpose" else level.G[gop] @ mf(level.Gsrc[gop])
                    Wf = float(np.sum(F * dx))
                    Ws = float(np.sum(f * dq))
                    D = Wf - Ws
                    big = max(abs(Wf), abs(Ws))
                    gross = float(np.sum(np.linalg.norm(F, axis=1) * np.linalg.norm(du_a, axis=1)))
                    W_ref = float(np.sum(np.linalg.norm(F, axis=1) * panel_scale(mf, level)))
                    op_def = dx - Tt_dq
                    ref = rms_norm(du_a)
                    W_id_f = float(np.sum(Tt_dq * F))
                    row = {
                        "n_span": level.n, "family": level.family, "nx": level.nx, "ny": level.ny,
                        "h_panel_m": level.span / level.n, "force_op": top, "geom_op": gop,
                        "mode": mname, "mode_class": ("rigid" if mname in RIGID_MODES else
                                                      "finite" if mname in FINITE_MODES else "deformation"),
                        "force": fname, "W_fluid_J": Wf, "W_solid_J": Ws, "D_J": D,
                        # e_W: defect relative to the reference work sum_a |F_a| U_a (well
                        # defined for every mode); e_W_paper: |D| / max(|dW_f|, |dW_s|)
                        # (ill-conditioned when the mode does ~no work at x_a, e.g. a
                        # twist about the bound vortex); e_W_gross: |D| / sum |F_a||du(x_a)|.
                        "W_ref_J": W_ref,
                        "e_W": abs(D) / W_ref if W_ref > 1e-300 else float("nan"),
                        "e_W_paper": abs(D) / big if big > 1e-300 else float("nan"),
                        "e_W_gross": abs(D) / gross if gross > 1e-300 else float("nan"),
                        "op_defect_rel": rms_norm(op_def) / ref if ref > 0 else float("nan"),
                        "geom_err_rel": rms_norm(dx - du_a) / ref if ref > 0 else float("nan"),
                        "geom_err_max_m": float(np.max(np.linalg.norm(dx - du_a, axis=1))),
                        "geom_err_rms_m": rms_norm(dx - du_a),
                        "transpose_geom_err_rms_m": rms_norm(Tt_dq - du_a),
                        "transpose_geom_err_rel": rms_norm(Tt_dq - du_a) / ref if ref > 0 else float("nan"),
                        "theorem2_bound_ratio": abs(D) / max(float(np.sum(np.linalg.norm(F, axis=1)))
                                                              * float(np.max(np.linalg.norm(op_def, axis=1))), 1e-300),
                        # The former metric: (T_F^T dq).F - dq.(T_F F), an adjoint identity
                        # (round-off for any T_F; audit F14), same normalisation as e_W.
                        "e_W_identity_adjoint": abs(W_id_f - Ws) / W_ref if W_ref > 1e-300 else float("nan"),
                    }
                    if mname in FINITE_MODES:
                        # moment balance about the origin in the DEFORMED configuration
                        Mf_def = np.cross(level.xa + du_a, F).sum(axis=0)
                        Ms_def = np.cross(Xs + dq, f).sum(axis=0)
                        row["e_M_deformed"] = float(np.linalg.norm(Ms_def - Mf_def) / np.linalg.norm(Mf_def))
                    if mname in TWIST_BETA_PRIME:
                        # Proposition 2: e_a = beta'(y_a)(mu^G_a - mu^W_a) + r_a, |r_a| = O(h^2).
                        mu_w, mu_g = mixed_moments(level, top, T, gop)
                        bp = TWIST_BETA_PRIME[mname](level.xa[:, 1])
                        D_mu = float(np.sum(F[:, 2] * bp * (mu_g - mu_w)))
                        row["D_mu_pred_J"] = D_mu
                        row["e_W_mu_pred"] = abs(D_mu) / W_ref if W_ref > 1e-300 else float("nan")
                        row["e_W_remainder"] = abs(D - D_mu) / W_ref if W_ref > 1e-300 else float("nan")
                    if theta is not None and np.any(theta != 0):
                        # Corollary: for a rigid rotation and a G exact on rigid motions,
                        # D = -theta . r_M (r_M = M_solid - M_fluid about the rotation centre).
                        row["corollary_D_pred_J"] = float(-np.dot(theta, rM))
                    rows.append(row)
    return rows, wrows


# ----------------------------------------------------------------------------
# Julia replica check
# ----------------------------------------------------------------------------
def julia_check(level: Level, out_dir: Path, julia_project: str):
    rng = np.random.default_rng(3)
    dq = rng.standard_normal((level.N, 3)) * 1e-2
    le, te = level.Gst["crm"][0] @ dq, level.Gst["crm"][1] @ dq
    payload = {"span": level.span, "root_chord": level.chord, "n_span": level.n, "eta_cp": level.eta_cp,
               "eta_bv": level.eta_bv, "eta_span": list(level.tr_crm.eta_span_comm),
               "u_le": le.tolist(), "u_te": te.tolist()}
    fin, fout = out_dir / "replica_in.json", out_dir / "replica_julia_out.json"
    fin.write_text(json.dumps(payload))
    cmd = ["julia", f"--project={julia_project}", str(HERE / "fluid_geometry_check.jl"), str(fin), str(fout)]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return {"status": "failed", "stderr": proc.stderr[-3000:]}
    jl = json.loads(fout.read_text())
    ref = np.array(jl["force_points_ref"])
    dx_julia = np.array(jl["force_points_deformed"]) - ref
    dx_py = level.B_le @ le + level.B_te @ te
    return {
        "status": "ok", "n_span": level.n, "family": level.family, "wall_s": time.perf_counter() - t0,
        "max_abs_diff_force_point_displacement_m": float(np.max(np.abs(dx_julia - dx_py))),
        "max_abs_force_point_displacement_m": float(np.max(np.abs(dx_py))),
        "max_abs_diff_reference_force_points_m": float(np.max(np.abs(ref - level.xa))),
        "max_abs_diff_station_y_m": float(np.max(np.abs(np.array(jl["ys_ref"]) - level.y_st))),
        "max_abs_diff_node_y_m": float(np.max(np.abs(np.array(jl["yn_ref"]) - level.y_nodes))),
        "solid_station_y_vs_fluid_m": float(np.max(np.abs(level.xa[:, 1] - np.array(jl["ys_ref"])))),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--levels", default=",".join(map(str, LEVELS)))
    ap.add_argument("--families", default="matched,nonmatching,baseline")
    ap.add_argument("--out", default=str(HERE / "results" / "operator"))
    ap.add_argument("--no-julia-check", action="store_true")
    ap.add_argument("--julia-check-level", type=int, default=40)
    ap.add_argument("--rbf-p2-max-nodes", type=int, default=RBF_P2_MAX_NODES,
                    help="skip rbf_p2 at levels whose P2 trace has more nodes (memory)")
    ap.add_argument("--julia-project", default=os.environ.get("VARFLEXI_JULIA_PROJECT", str(ROOT.parent)))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base = load_baseline()
    levels = [int(v) for v in a.levels.split(",") if v]
    fams = [f for f in a.families.split(",") if f]
    rows, wrows, oprows, mrows = [], [], [], []
    replica = None
    t_start = time.perf_counter()
    for fam in fams:
        for n in levels:
            if fam in FAMILY_LEVELS and n not in FAMILY_LEVELS[fam]:
                continue
            t0 = time.perf_counter()
            lev = Level(n, fam, base, a.rbf_p2_max_nodes)
            modes, x0 = make_modes(lev.span, lev.chord, lev.eta_force)
            forces = make_forces(lev.xa, lev.span)
            r, w = evaluate(lev, modes, x0, forces)
            rows += r
            wrows += w
            mrows += stencil_moments(lev)
            oprows.append({"n_span": n, "family": fam, "nx": lev.nx, "ny": lev.ny, "n_interface_nodes": lev.N,
                           "n_p2_trace": lev.n_p2_trace, "rbf_p2_skipped": lev.rbf_p2_skipped,
                           "rbf_radius_used_m": lev.rbf_radius_used,
                           **{f"selfcheck_{k}": v for k, v in lev.selfcheck.items()},
                           **{f"mc_crm_{k}": v for k, v in lev.mc_stats.items() if not k.endswith("_ids")},
                           **{f"mcmix_{k}": v for k, v in lev.mix_stats.items() if not k.endswith("_ids")},
                           **{f"line_{k}": v for k, v in lev.line_stats.items()},
                           **lev.timings, "level_wall_s": time.perf_counter() - t0})
            print(f"[{fam}] n_span={n}: N={lev.N}, {time.perf_counter() - t0:.1f}s, "
                  f"selfcheck max={max(v for k, v in lev.selfcheck.items() if not k.startswith('operator')):.1e}",
                  flush=True)
            if not a.no_julia_check and replica is None and n == a.julia_check_level and fam == "matched":
                replica = julia_check(lev, out, a.julia_project)
                print(f"  Julia replica check: {replica}", flush=True)
            pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
            pd.DataFrame(wrows).to_csv(out / "wrench.csv", index=False)
            pd.DataFrame(oprows).to_csv(out / "operators.csv", index=False)
            pd.DataFrame(mrows).to_csv(out / "stencil_moments.csv", index=False)
    (out / "replica_check.json").write_text(json.dumps(replica or {"status": "not run"}, indent=2))
    (out / "run_info.json").write_text(json.dumps({
        "levels": levels,
        "families": {f: {n: FAMILIES[f](n) for n in levels if n in FAMILY_LEVELS.get(f, levels)} for f in fams},
        "force_ops": FORCE_OPS, "geom_ops": GEOM_OPS, "modes": MODES, "forces": FORCES,
        "translation_m": TRANSLATION, "rotation_rad": ROTATION,
        "baseline": str(BASELINE), "wall_s": time.perf_counter() - t_start}, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Independent linear flutter / divergence estimate for the flutter study (revision plan P1).

Structure: the linear Reissner--Mindlin P2 plate of the solver (same mesh, E, nu, rho_s, h,
clamped root), in vacuo modes from K phi = Omega^2 M phi (scipy shift-invert Lanczos), mass
normalised, with the solver's Rayleigh damping C = eta_m M + eta_k K (modal: eta_m + eta_k Omega^2).

Aerodynamics: Theodorsen strip theory (incompressible, harmonic) on n_strip spanwise strips,
reference point at mid-chord (a = 0).  Per strip, heave h = -w(x_mid) (down positive) and
pitch alpha = (w_LE - w_TE)/c (nose up) of each mode.  Lift (up) and moment about mid-chord
(nose up) per unit span, b = c/2, C(k) Theodorsen's function:

    L = pi rho b^2 (h'' + U alpha') + s 2 pi rho U b C(k) [h' + U alpha + (b/2) alpha']
    M = pi rho b^2 (-(U b/2) alpha' - (b^2/8) alpha'') + s pi rho U b^2 C(k) [h' + U alpha + (b/2) alpha']

s scales the circulatory part to the finite-wing lift slope, s = AR/(AR + 2) (``--lift-slope ar``,
default; AR = span/chord of the isolated wing) or 1 (``--lift-slope 2d``).  The generalised force
on mode i is A_ij = int (-L_j h_i + M_j alpha_i) dy.  This is a linear, strip-theory,
no-tip-loss estimate: it is meant to bracket the onset found by the coupled rVPM U-sweep, not to
replace it.

p-k method: for each mode, iterate p^2 I + p (C - A_I(k)/omega) + (Omega^2 - A_R(k)) = 0 with
k = omega b / U until omega converges; damping ratio zeta = -Re(p)/|p|.  Flutter: the lowest U
where a mode with omega > 0 crosses zeta = 0.  Divergence: the lowest U with a real root of
Omega^2 - A(k = 0, U) (closed form, A ~ U^2).

Usage (from the repository root, FEniCS env):
    python studies/flutter/linear_pk.py --config studies/flutter/results/<set>/<case>/config  (or)
    python studies/flutter/linear_pk.py --E 4e7 --u 8:40:33 --out studies/flutter/results/linear_pk
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.special import hankel2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASELINE = ROOT / "studies" / "common" / "baseline"


def theodorsen(k):
    k = max(float(k), 1.0e-8)
    h0, h1 = hankel2(0, k), hankel2(1, k)
    return h1 / (h1 + 1j * h0)


def load_params(config_dir: Path | None, overrides: dict) -> dict:
    import yaml
    cdir = Path(config_dir) if config_dir else BASELINE
    s = yaml.safe_load((cdir / "solid_params.yaml").read_text())
    f = yaml.safe_load((cdir / "fluid_params.yaml").read_text())
    p = {"span": float(s["span"]), "chord": float(s["root_chord"]), "tip_chord": float(s["tip_chord"]),
         "thickness_ratio": float(s["thickness_ratio"]), "E": float(s["E"]), "nu": float(s["nu"]),
         "rho_s": float(s["rho_s"]), "kappa_shear": float(s["kappa_shear"]),
         "eta_m": float(s.get("eta_m", 0.0)), "eta_k": float(s.get("eta_k", 0.0)),
         "nx": int(s["nx"]), "ny": int(s["ny"]), "rho": float(f["rho"]), "sweep": float(s.get("leading_edge_sweep", 0.0))}
    p.update({k: v for k, v in overrides.items() if v is not None})
    if abs(p["tip_chord"] - p["chord"]) > 1e-12 or abs(p["sweep"]) > 1e-12:
        raise ValueError("strip theory here assumes a rectangular unswept plate")
    return p


def plate_modes(p: dict, n_modes: int, n_strip: int):
    """Mass-normalised in vacuo modes and their strip heave/pitch shapes."""
    sys.path.insert(0, str(ROOT / "solid"))
    from dolfin import Constant, Function, Point, as_backend_type, assemble, set_log_level  # noqa: F401
    from utils import ReissnerMindlinModel, SolidDomain
    set_log_level(40)
    dom = SolidDomain(span=p["span"], root_chord=p["chord"], tip_chord=p["chord"], thickness_ratio=p["thickness_ratio"],
                      leading_edge_sweep=0.0, nx=p["nx"], ny=p["ny"], n_span_comm=n_strip, span_sampling_mode="midpoint")
    model = ReissnerMindlinModel(domain=dom, E=p["E"], nu=p["nu"], rho_s=p["rho_s"], eta_m=0.0, eta_k=0.0,
                                 kappa_shear=p["kappa_shear"], dt=Constant(1e-3))
    K = assemble(model.stiffness_form(model.dq_trial, model.q_test))
    M = assemble(model.mass_form(model.dq_trial, model.q_test))

    def to_csr(A):
        m = as_backend_type(A).mat()
        indptr, indices, data = m.getValuesCSR()
        return sp.csr_matrix((data, indices, indptr), shape=m.getSize())
    Ks, Ms = to_csr(K), to_csr(M)
    fixed = set()
    for bc in model.bcs:
        fixed.update(int(d) for d in bc.get_boundary_values().keys())
    free = np.array(sorted(set(range(Ks.shape[0])) - fixed), dtype=np.int64)
    Kf, Mf = Ks[free][:, free].tocsc(), Ms[free][:, free].tocsc()
    lam, phi = spla.eigsh(Kf, k=n_modes, M=Mf, sigma=0.0, which="LM")
    order = np.argsort(lam)
    lam, phi = lam[order], phi[:, order]
    phi = phi / np.sqrt(np.einsum("ij,ij->j", phi, Mf @ phi))[None, :]
    c = p["chord"]
    y = (np.arange(n_strip) + 0.5) * p["span"] / n_strip
    H = np.zeros((n_strip, n_modes))
    AL = np.zeros((n_strip, n_modes))
    kinds = []
    q = Function(model.V)
    eps = 1e-9
    for j in range(n_modes):
        vec = np.zeros(Ks.shape[0])
        vec[free] = phi[:, j]
        q.vector().set_local(vec)
        q.vector().apply("insert")
        for i, yi in enumerate(y):
            w_le = q(Point(eps, yi))[2]
            w_mid = q(Point(0.5 * c, yi))[2]
            w_te = q(Point(c - eps, yi))[2]
            H[i, j] = -w_mid
            AL[i, j] = (w_le - w_te) / c
        bend = np.sqrt(np.mean(H[:, j] ** 2))
        tors = np.sqrt(np.mean((AL[:, j] * c / 2) ** 2))
        kinds.append("bending" if bend > 2 * tors else ("torsion" if tors > 2 * bend else "mixed"))
    omega = np.sqrt(np.maximum(lam, 0.0))
    # in-plane (membrane) modes have no heave or pitch: drop them from the aeroelastic basis
    keep = np.array([np.max(np.abs(H[:, j])) + np.max(np.abs(AL[:, j])) * c > 1e-6 * np.max(np.abs(H) + np.abs(AL) * c)
                     for j in range(n_modes)])
    return {"omega": omega[keep], "H": H[:, keep], "AL": AL[:, keep], "y": y, "dy": p["span"] / n_strip,
            "kind": [k for k, kp in zip(kinds, keep) if kp], "n_dof": int(len(free))}


def aero_matrix(modes, p, U, omega, s_c):
    """Complex generalised aerodynamic matrix A(k) (n_modes x n_modes) at frequency omega."""
    b = 0.5 * p["chord"]
    rho = p["rho"]
    k = omega * b / U
    C = theodorsen(k)
    H, AL, dy = modes["H"], modes["AL"], modes["dy"]
    iw = 1j * omega
    # complex amplitudes of L, M per strip for unit modal amplitude of each mode (columns)
    hd, ad = iw * H, iw * AL
    hdd, add = -omega ** 2 * H, -omega ** 2 * AL
    Q = hd + U * AL + 0.5 * b * ad
    L = np.pi * rho * b ** 2 * (hdd + U * ad) + s_c * 2 * np.pi * rho * U * b * C * Q
    Mm = np.pi * rho * b ** 2 * (-(U * b / 2) * ad - (b ** 2 / 8) * add) + s_c * np.pi * rho * U * b ** 2 * C * Q
    return (-(H.T @ L) + AL.T @ Mm) * dy


def pk_sweep(modes, p, speeds, s_c, tol=1e-7, maxit=200):
    om0 = modes["omega"]
    n = len(om0)
    Cm = np.diag(p["eta_m"] + p["eta_k"] * om0 ** 2)
    K = np.diag(om0 ** 2)
    rows = []
    prev = {r: om0[r] for r in range(n)}
    for U in speeds:
        for r in range(n):
            om = max(prev[r], 1e-3)
            p_sel = None
            for _ in range(maxit):
                A = aero_matrix(modes, p, U, om, s_c)
                AR, AI = A.real, A.imag
                Ceff = Cm - AI / om
                Keff = K - AR
                # companion form of p^2 I + p Ceff + Keff
                Z = np.zeros((n, n))
                Acomp = np.block([[Z, np.eye(n)], [-Keff, -Ceff]])
                ev, evec = np.linalg.eig(Acomp)
                cand = ev[ev.imag > -1e-12]
                if cand.size == 0:
                    break
                j = int(np.argmin(np.abs(cand.imag - om)))
                p_sel = cand[j]
                om_new = max(abs(p_sel.imag), 1e-6)
                if abs(om_new - om) < tol * max(om, 1.0):
                    om = om_new
                    break
                om = 0.5 * (om + om_new)
            if p_sel is None:
                continue
            prev[r] = max(om, 1e-3)
            zeta = -p_sel.real / max(abs(p_sel), 1e-300)
            rows.append({"U_m_s": float(U), "mode": r, "kind": modes["kind"][r], "f_vacuo_hz": float(om0[r] / (2 * np.pi)),
                         "f_hz": float(abs(p_sel.imag) / (2 * np.pi)), "damping_ratio": float(zeta),
                         "k_reduced": float(abs(p_sel.imag) * 0.5 * p["chord"] / U)})
    return rows


def divergence_speed(modes, p, s_c):
    """Lowest U with det(Omega^2 - A(k=0, U)) = 0; A(0, U) = U^2 A1 (real)."""
    A1 = aero_matrix(modes, {**p}, 1.0, 1e-9, s_c).real
    K = np.diag(modes["omega"] ** 2)
    lam = sla.eigvals(K, A1)
    lam = lam[np.isfinite(lam)]
    pos = lam[(np.abs(lam.imag) < 1e-6 * np.abs(lam)) & (lam.real > 0)].real
    return float(np.sqrt(pos.min())) if pos.size else float("inf")


def flutter_onset(rows):
    """Lowest speed where a mode with f > 0.05 Hz crosses zero damping (linear interpolation)."""
    import pandas as pd
    d = pd.DataFrame(rows)
    best = None
    for r, g in d.groupby("mode"):
        g = g.sort_values("U_m_s")
        z, U, f = g.damping_ratio.values, g.U_m_s.values, g.f_hz.values
        for i in range(1, len(z)):
            if z[i - 1] > 0 >= z[i] and f[i] > 0.05:
                t = z[i - 1] / (z[i - 1] - z[i])
                Uf = U[i - 1] + t * (U[i] - U[i - 1])
                cand = {"U_flutter_m_s": float(Uf), "f_flutter_hz": float(f[i - 1] + t * (f[i] - f[i - 1])), "mode": int(r),
                        "kind": g.kind.iloc[0]}
                if best is None or Uf < best["U_flutter_m_s"]:
                    best = cand
                break
    return best


def run(p, speeds, n_modes=10, n_strip=40, lift_slope="ar", out: Path | None = None):
    modes = plate_modes(p, n_modes, n_strip)
    AR = p["span"] / p["chord"]
    s_c = AR / (AR + 2.0) if lift_slope == "ar" else 1.0
    rows = pk_sweep(modes, p, speeds, s_c)
    U_D = divergence_speed(modes, p, s_c)
    fl = flutter_onset(rows)
    summary = {"params": p, "lift_slope": lift_slope, "lift_slope_factor": s_c, "n_modes_aero": len(modes["omega"]),
               "n_strip": n_strip, "f_vacuo_hz": (modes["omega"] / (2 * np.pi)).tolist(), "mode_kind": modes["kind"],
               "U_divergence_m_s": U_D, "flutter": fl,
               "first_instability": ("flutter" if fl and fl["U_flutter_m_s"] < U_D else "divergence"),
               "method": "linear Reissner-Mindlin P2 modes + Theodorsen strip theory, p-k"}
    if out is not None:
        import pandas as pd
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out / "pk_roots.csv", index=False)
        (out / "pk_summary.json").write_text(json.dumps(summary, indent=2))
    return summary, rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=None, help="config dir (solid/fluid_params.yaml); default studies/common/baseline")
    ap.add_argument("--E", type=float, default=None)
    ap.add_argument("--rho-s", type=float, default=None)
    ap.add_argument("--thickness-ratio", type=float, default=None)
    ap.add_argument("--rho", type=float, default=None, help="air density")
    ap.add_argument("--eta-m", type=float, default=None)
    ap.add_argument("--eta-k", type=float, default=None)
    ap.add_argument("--nx", type=int, default=12)
    ap.add_argument("--ny", type=int, default=48)
    ap.add_argument("--u", default="4:60:57", help="U range start:stop:n [m/s]")
    ap.add_argument("--modes", type=int, default=10)
    ap.add_argument("--strips", type=int, default=40)
    ap.add_argument("--lift-slope", choices=("ar", "2d"), default="ar")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    p = load_params(a.config, {"E": a.E, "rho_s": a.rho_s, "thickness_ratio": a.thickness_ratio, "rho": a.rho,
                               "eta_m": a.eta_m, "eta_k": a.eta_k, "nx": a.nx, "ny": a.ny})
    u0, u1, nu = a.u.split(":")
    speeds = np.linspace(float(u0), float(u1), int(nu))
    summary, _ = run(p, speeds, a.modes, a.strips, a.lift_slope, Path(a.out) if a.out else None)
    f = summary["flutter"]
    print(f"modes (Hz): {', '.join(f'{v:.2f} {k}' for v, k in zip(summary['f_vacuo_hz'], summary['mode_kind']))}")
    print(f"divergence U_D = {summary['U_divergence_m_s']:.2f} m/s; flutter "
          + (f"U_F = {f['U_flutter_m_s']:.2f} m/s at {f['f_flutter_hz']:.2f} Hz (mode {f['mode']}, {f['kind']})" if f else "not found in range")
          + f"; first instability: {summary['first_instability']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

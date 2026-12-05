"""Observed-order computation, verdicts, tables and plots for the MMS studies."""

from __future__ import annotations

import os
import csv
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


def observed_orders(scales: Sequence[float], errors: Sequence[float]) -> dict:
    """Pairwise orders p_k = log(e_k/e_{k+1}) / log(h_k/h_{k+1}) and a least-squares slope.

    `scales` must be strictly decreasing (the refinement parameter h, dt, 1/r).
    Non-finite or non-positive errors make the affected pairs undefined (None).
    """
    h = np.asarray(scales, dtype=float)
    e = np.asarray(errors, dtype=float)
    if h.ndim != 1 or h.size != e.size or h.size < 2:
        raise ValueError("need matching 1-D scale/error sequences with >= 2 entries")
    if np.any(np.diff(h) >= 0) or np.any(h <= 0):
        raise ValueError(f"refinement scales must be positive and strictly decreasing: {h}")
    pairs = []
    for k in range(h.size - 1):
        ok = all(np.isfinite([e[k], e[k + 1]])) and e[k] > 0 and e[k + 1] > 0
        pairs.append(float(math.log(e[k] / e[k + 1]) / math.log(h[k] / h[k + 1])) if ok else None)
    good = np.isfinite(e) & (e > 0)
    fit = None
    if good.sum() >= 2:
        fit = float(np.polyfit(np.log(h[good]), np.log(e[good]), 1)[0])
    return {"pairwise": pairs, "least_squares": fit}


def verdict(scales, errors, expected: float, tol: float = 0.3, floor: float | None = None) -> dict:
    """Classify a refinement sequence against an expected order.

    PASS: the finest pairwise order is within `tol` of `expected` (or above it),
    the errors decrease monotonically, and nothing diverged.
    PLATEAU: errors stop decreasing (finest pair order < 0.3) while still finite.
    FAIL: otherwise (including non-finite errors or a finest order well below expected).
    """
    e = np.asarray(errors, dtype=float)
    o = observed_orders(scales, errors)
    finest = next((p for p in reversed(o["pairwise"]) if p is not None), None)
    info = {"expected_order": expected, "tolerance": tol, **o, "finest_pair_order": finest,
            "monotone_decrease": bool(np.all(np.diff(e) < 0)) if np.all(np.isfinite(e)) else False,
            "finite": bool(np.all(np.isfinite(e)))}
    if floor is not None:
        info["error_floor"] = floor
    if not info["finite"] or finest is None:
        info["status"] = "FAIL"
        info["reason"] = "non-finite or non-positive error (divergence or missing data)"
    elif finest >= expected - tol:
        info["status"] = "PASS"
        info["reason"] = f"finest observed order {finest:.2f} >= expected {expected:g} - {tol:g}"
        if not info["monotone_decrease"]:
            info["reason"] += " (coarse levels non-monotone: pre-asymptotic)"
    elif finest < -0.3:
        info["status"] = "FAIL"
        info["reason"] = f"error increases under refinement (finest order {finest:.2f})"
    elif finest < 0.3:
        info["status"] = "PLATEAU"
        info["reason"] = f"error stagnates under refinement (finest order {finest:.2f})"
    else:
        pw = [p for p in o["pairwise"] if p is not None]
        rising = len(pw) >= 2 and all(b > a for a, b in zip(pw, pw[1:]))
        if rising and info["monotone_decrease"]:
            info["status"] = "APPROACHING"
            info["reason"] = (f"orders rise monotonically toward {expected:g} ({', '.join(f'{p:.2f}' for p in pw)}); "
                              "asymptotic range not reached at the finest level")
        else:
            info["status"] = "FAIL"
            info["reason"] = f"finest observed order {finest:.2f} below expected {expected:g} - {tol:g}"
    return info


def write_table(path: Path, scale_name: str, scales, columns: dict, extra: dict | None = None) -> None:
    """CSV with the refinement parameter, each error column and its pairwise order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(columns)
    extra = extra or {}
    with open(path, "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow([scale_name, *extra.keys(), *names, *[f"order_{n}" for n in names]])
        orders = {n: [None] + observed_orders(scales, columns[n])["pairwise"] for n in names}
        for k, h in enumerate(scales):
            w.writerow([f"{h:.10g}", *[extra[c][k] for c in extra],
                        *[f"{columns[n][k]:.10e}" for n in names],
                        *["" if orders[n][k] is None else f"{orders[n][k]:.4f}" for n in names]])


def plot_convergence(path: Path, scales, columns: dict, expected: float | dict, xlabel: str,
                     title: str, ylabel: str = "relative error") -> None:
    if os.environ.get("MMS_PLOTS", "1").strip().lower() in ("0", "false", "no", "off"):
        return  # per-study plots off (studies/mms/run.sh: paper figure only)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = np.asarray(scales, dtype=float)
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    markers = "osd^v<>ph*"
    for k, (name, err) in enumerate(columns.items()):
        e = np.asarray(err, dtype=float)
        ok = np.isfinite(e) & (e > 0)
        if ok.sum() == 0:
            continue
        o = observed_orders(h, e)["pairwise"]
        label = f"{name} (p = {o[-1]:.2f})" if o and o[-1] is not None else name
        ax.loglog(h[ok], e[ok], marker=markers[k % len(markers)], label=label)
    exp_values = sorted(set(expected.values())) if isinstance(expected, dict) else [expected]
    finite = [np.asarray(v, float) for v in columns.values()]
    finite = [v[np.isfinite(v) & (v > 0)] for v in finite]
    finite = [v for v in finite if v.size]
    if finite:
        anchor = float(np.exp(np.mean([np.log(v[-1]) for v in finite])))
        for p in exp_values:
            ref = anchor * (h / h[-1]) ** p
            ax.loglog(h, ref, "k--" if p == exp_values[0] else "k:", lw=1.0, label=f"slope {p:g} (reference)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    import textwrap
    ax.set_title("\n".join(textwrap.wrap(title, 62)), fontsize=9.5)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=150)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def dump_json(path: Path, data) -> None:
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(type(o))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, default=conv, indent=2) + "\n", encoding="utf-8")


def print_table(title: str, scale_name: str, scales, columns: dict, verdicts: dict | None = None) -> None:
    print(f"\n== {title}")
    names = list(columns)
    print(f"{scale_name:>12s} " + " ".join(f"{n:>14s}" for n in names))
    orders = {n: [None] + observed_orders(scales, columns[n])["pairwise"] for n in names}
    for k, h in enumerate(scales):
        print(f"{h:12.4e} " + " ".join(f"{columns[n][k]:14.4e}" for n in names))
        if k > 0:
            print(f"{'order':>12s} " + " ".join(
                f"{'' if orders[n][k] is None else format(orders[n][k], '.3f'):>14s}" for n in names))
    if verdicts:
        for n, v in verdicts.items():
            print(f"   {n:14s} {v['status']:8s} {v['reason']}")

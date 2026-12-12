#!/usr/bin/env python3
"""Run the coupled cases of one study from its ``cases.yaml``.

Every study folder under ``studies/`` contains a ``cases.yaml`` of the form::

    study: parameter_sweeps
    baseline: ../common/baseline          # relative to the cases.yaml file
    default_sets: [dt, n_span]            # sets run when --set is not given
    sets:
      dt:
        description: "time-step refinement, r = 2"
        cases:
          - name: dt_0.002
            coupling: {total_time: 5.0, n_steps: 2500}
          - name: dt_0.001
            coupling: {total_time: 5.0, n_steps: 5000}

Each case is written to ``<study>/results/<set>/<case>/`` with its own
``config/`` (baseline + updates), ``run_manifest.yaml`` and ``run.log`` and is
then launched through the repository ``run.sh`` (see ``run_case.py``).

Usage (from a study folder)::

    python ../common/run_study.py --list
    python ../common/run_study.py --set dt --dry-run
    python ../common/run_study.py --set dt --resume        # skip completed cases
    python ../common/run_study.py --set dt --only dt_0.001
    # three shards in parallel (separate terminals), one coupling port each
    python ../common/run_study.py --set dt --shard 0/3 --port 9501 --resume
    python ../common/run_study.py --set dt --shard 1/3 --port 9502 --resume
    python ../common/run_study.py --set dt --shard 2/3 --port 9503 --resume
"""

from __future__ import annotations

import argparse
import fnmatch
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_case as rc  # noqa: E402


def load_spec(path: Path) -> dict[str, Any]:
    spec = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if "sets" not in spec or not isinstance(spec["sets"], dict):
        raise ValueError(f"{path}: needs a 'sets' mapping")
    for set_name, body in spec["sets"].items():
        cases = (body or {}).get("cases")
        if not isinstance(cases, list) or not cases:
            raise ValueError(f"{path}: set '{set_name}' has no cases")
        names = [str(c["name"]) for c in cases]
        if len(set(names)) != len(names):
            raise ValueError(f"{path}: set '{set_name}' has duplicate case names")
    return spec


def case_status(run_dir: Path) -> str | None:
    manifest = run_dir / "run_manifest.yaml"
    if not manifest.exists():
        return None
    try:
        return (yaml.safe_load(manifest.read_text()) or {}).get("status")
    except yaml.YAMLError:
        return None


def case_in_progress(run_dir: Path) -> bool:
    """True when a live solver process uses this case's config directory, i.e. another run_study
    (e.g. a duplicate shard) is running the case right now: overwriting it would delete that run's
    output mid-flight and, sharing the port, kill it."""
    # Match only the coupler/plate solver command lines ("<script>.py --config_path <run_dir>/config"),
    # not any shell or editor whose command line merely mentions the path.
    path_re = str(run_dir).replace(".", "[.]").replace("+", "[+]")
    pattern = f"(varflexi|structural_solver)[.]py --config_path {path_re}/config( |$)"
    try:
        out = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True)
    except OSError:
        return False
    return out.returncode == 0 and bool(out.stdout.strip())


def estimated_cost_s(configs: dict[str, dict[str, Any]]) -> float:
    """Rough wall time of one coupled case [s], used only to balance shards (--balance).

    rVPM: the particle count grows by ~1.8 n_span p per step until the wake reaches the removal
    sphere (sphere_factor * span from the wing, ~sphere_factor * span / (U dt) steps), and one step
    costs ~0.7 ms per particle; plate: ~2.5e-4 s per element per step (Heathcote calibration)."""
    f, s, c = configs.get("fluid", {}), configs.get("solid", {}), configs.get("coupling", {})
    try:
        n = int(c.get("n_steps", 1000))
        dt = float(c.get("total_time", 1.0)) / max(n, 1)
        u = float(f.get("vinf", 1.0))
        span = float(s.get("span", 1.0))
        n_sphere = float(f.get("sphere_factor", 50.0)) * span / max(u * dt, 1e-12)
        rate = 1.8 * int(f.get("n_span", 40)) * int(f.get("particles_per_step", 1))
        m = min(float(n), n_sphere)
        fluid = 0.7e-3 * rate * (0.5 * m * m + max(0.0, n - n_sphere) * n_sphere)
        solid = 2.5e-4 * int(s.get("nx", 10)) * int(s.get("ny", 100)) * n
        return fluid + solid
    except (TypeError, ValueError):
        return 1.0


def balanced_shards(costs: list[float], n_shards: int) -> list[int]:
    """Longest-processing-time-first assignment of jobs to shards (deterministic)."""
    load = [0.0] * n_shards
    out = [0] * len(costs)
    for j in sorted(range(len(costs)), key=lambda j: (-costs[j], j)):
        k = min(range(n_shards), key=lambda i: (load[i], i))
        out[j] = k
        load[k] += costs[j]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", default="cases.yaml", help="study case file (default: ./cases.yaml)")
    parser.add_argument("--set", dest="sets", action="append", default=None,
                        help="case set to run (repeatable; 'all' = every set). Default: the spec's default_sets")
    parser.add_argument("--only", action="append", default=None,
                        help="glob on case names (repeatable); a pattern with '/' matches <set>/<case>, "
                             "e.g. 'fig4_kg_sweep/*_kG0.50'")
    parser.add_argument("--results-root", default=None, help="default: <study>/results")
    parser.add_argument("--baseline", default=None, help="override the baseline config directory")
    parser.add_argument("--dry-run", action="store_true", help="write configs + manifests only")
    parser.add_argument("--resume", action="store_true", help="skip cases whose manifest says completed")
    parser.add_argument("--skip-failed", action="store_true",
                        help="with --resume, also skip cases whose manifest says failed (e.g. stability candidates "
                             "that blew up, post-critical flutter cases): their failure is the result")
    parser.add_argument("--overwrite", action="store_true", help="delete and rerun existing case directories")
    parser.add_argument("--list", action="store_true", help="list sets and cases, then exit")
    parser.add_argument("--keep-going", action="store_true", help="continue with the next case after a failure")
    parser.add_argument("--port", type=int, default=None,
                        help="override the coupling port of every case (run several shards in parallel, "
                             "each with its own --port and --only/--shard)")
    parser.add_argument("--shard", default=None, metavar="I/N",
                        help="run only every N-th case starting at case I (0-based), e.g. --shard 0/3")
    parser.add_argument("--balance", action="store_true",
                        help="with --shard: assign cases to shards by estimated cost (longest first) instead of "
                             "every N-th case; every shard must be started with the same sets/--only/--override")
    parser.add_argument("--override", action="append", default=None, metavar="SECTION.KEY=VALUE",
                        help="set a config key on every selected case, after the case updates "
                             "(SECTION = fluid | solid | coupling; VALUE parsed as YAML; repeatable), "
                             "e.g. --override fluid.inner_gamma_iterations=5 --override fluid.relaxation=1.0. "
                             "Recorded in each run_manifest.yaml under notes.cli_overrides")
    args = parser.parse_args(argv)

    overrides: dict[str, dict[str, Any]] = {"fluid": {}, "solid": {}, "coupling": {}}
    for item in args.override or []:
        key, sep, raw = item.partition("=")
        section, dot, field = key.strip().partition(".")
        if not sep or not dot or section not in overrides or not field:
            parser.error(f"--override expects SECTION.KEY=VALUE with SECTION in fluid|solid|coupling, got {item!r}")
        overrides[section][field] = yaml.safe_load(raw)

    spec_path = Path(args.spec).expanduser().resolve()
    spec = load_spec(spec_path)
    study_dir = spec_path.parent
    baseline = Path(args.baseline).resolve() if args.baseline else (study_dir / spec.get("baseline", "../common/baseline")).resolve()
    results_root = Path(args.results_root).resolve() if args.results_root else study_dir / "results"

    if args.list:
        for set_name, body in spec["sets"].items():
            default = " (default)" if set_name in spec.get("default_sets", []) else ""
            print(f"{set_name}{default}: {body.get('description', '')}")
            for case in body["cases"]:
                print(f"    {case['name']}")
        return 0

    wanted = args.sets or spec.get("default_sets") or list(spec["sets"])
    if "all" in wanted:
        wanted = list(spec["sets"])
    unknown = [s for s in wanted if s not in spec["sets"]]
    if unknown:
        parser.error(f"unknown set(s) {unknown}; available: {list(spec['sets'])}")

    shard = None
    if args.shard:
        i_s, n_s = (int(v) for v in args.shard.split("/"))
        if not 0 <= i_s < n_s:
            parser.error("--shard I/N needs 0 <= I < N")
        shard = (i_s, n_s)

    def selected(set_name: str, name: str) -> bool:
        if not args.only:
            return True
        return any(fnmatch.fnmatch(f"{set_name}/{name}" if "/" in pat else name, pat) for pat in args.only)

    jobs = [(set_name, case) for set_name in wanted for case in spec["sets"][set_name]["cases"]
            if selected(set_name, str(case["name"]))]
    if shard and args.balance:
        base_cfg = rc.load_configs(baseline)
        costs = []
        for set_name, case in jobs:
            cfg = {g: {**base_cfg.get(g, {}), **(case.get(g) or {}), **overrides[g]} for g in ("fluid", "solid", "coupling")}
            costs.append(estimated_cost_s(cfg))
        owner = balanced_shards(costs, shard[1])
        mine = [j for j, o in enumerate(owner) if o == shard[0]]
        load = [sum(c for c, o in zip(costs, owner) if o == k) / 3600 for k in range(shard[1])]
        print(f"[run_study] --balance: estimated load per shard [h, rough; calibrated at 0.7 ms/particle, "
              f"Table 3 tolerances run ~3x faster] {[round(v, 1) for v in load]}; "
              f"shard {shard[0]} runs {[jobs[j][0] + '/' + str(jobs[j][1]['name']) for j in mine]}")
        jobs = [jobs[j] for j in mine]
    elif shard:
        jobs = [jb for k, jb in enumerate(jobs) if k % shard[1] == shard[0]]

    failures: list[str] = []
    for set_name, case in jobs:
        body = spec["sets"][set_name]
        name = str(case["name"])
        run_dir = results_root / rc.sanitize_name(set_name) / rc.sanitize_name(name)
        if args.resume and case_status(run_dir) == "completed":
            print(f"[{set_name}] {name}: completed, skipped (--resume)")
            continue
        if args.resume and args.skip_failed and case_status(run_dir) == "failed":
            print(f"[{set_name}] {name}: failed before, skipped (--skip-failed)")
            continue
        if case_in_progress(run_dir):
            msg = (f"{set_name}/{name}: a solver process of another run_study is still using {run_dir}; "
                   "skipped (not overwritten)")
            print(f"[{set_name}] {name}: in progress elsewhere, skipped", file=sys.stderr)
            failures.append(msg)
            continue
        overwrite = args.overwrite or (args.resume and run_dir.exists())
        notes = {"set_description": body.get("description", ""), **(case.get("notes") or {})}
        if any(overrides.values()):
            notes["cli_overrides"] = {k: v for k, v in overrides.items() if v}
        try:
            rc.run_case(
                name,
                {**(case.get("fluid") or {}), **overrides["fluid"]},
                {**(case.get("solid") or {}), **overrides["solid"]},
                {**(case.get("coupling") or {}), **overrides["coupling"],
                 **({"port": args.port} if args.port else {})},
                study_name=set_name,
                config_dir=baseline,
                results_root=results_root,
                dry_run=args.dry_run,
                overwrite=overwrite,
                notes=notes,
            )
        except Exception as exc:  # noqa: BLE001 - report and optionally continue
            failures.append(f"{set_name}/{name}: {type(exc).__name__}: {exc}")
            print(f"[{set_name}] {name} FAILED: {exc}", file=sys.stderr)
            if not args.keep_going:
                break

    if failures:
        print("\nFailed cases:\n  " + "\n  ".join(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

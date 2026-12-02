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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", default="cases.yaml", help="study case file (default: ./cases.yaml)")
    parser.add_argument("--set", dest="sets", action="append", default=None,
                        help="case set to run (repeatable; 'all' = every set). Default: the spec's default_sets")
    parser.add_argument("--only", action="append", default=None, help="glob on case names (repeatable)")
    parser.add_argument("--results-root", default=None, help="default: <study>/results")
    parser.add_argument("--baseline", default=None, help="override the baseline config directory")
    parser.add_argument("--dry-run", action="store_true", help="write configs + manifests only")
    parser.add_argument("--resume", action="store_true", help="skip cases whose manifest says completed")
    parser.add_argument("--overwrite", action="store_true", help="delete and rerun existing case directories")
    parser.add_argument("--list", action="store_true", help="list sets and cases, then exit")
    parser.add_argument("--keep-going", action="store_true", help="continue with the next case after a failure")
    parser.add_argument("--port", type=int, default=None,
                        help="override the coupling port of every case (run several shards in parallel, "
                             "each with its own --port and --only/--shard)")
    parser.add_argument("--shard", default=None, metavar="I/N",
                        help="run only every N-th case starting at case I (0-based), e.g. --shard 0/3")
    args = parser.parse_args(argv)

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

    failures: list[str] = []
    case_index = -1
    for set_name in wanted:
        body = spec["sets"][set_name]
        for case in body["cases"]:
            name = str(case["name"])
            if args.only and not any(fnmatch.fnmatch(name, pat) for pat in args.only):
                continue
            case_index += 1
            if shard and case_index % shard[1] != shard[0]:
                continue
            run_dir = results_root / rc.sanitize_name(set_name) / rc.sanitize_name(name)
            if args.resume and case_status(run_dir) == "completed":
                print(f"[{set_name}] {name}: completed, skipped (--resume)")
                continue
            overwrite = args.overwrite or (args.resume and run_dir.exists())
            notes = {"set_description": body.get("description", ""), **(case.get("notes") or {})}
            try:
                rc.run_case(
                    name,
                    case.get("fluid") or {},
                    case.get("solid") or {},
                    {**(case.get("coupling") or {}), **({"port": args.port} if args.port else {})},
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
        if failures and not args.keep_going:
            break

    if failures:
        print("\nFailed cases:\n  " + "\n  ".join(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

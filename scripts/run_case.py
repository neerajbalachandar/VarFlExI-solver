#!/usr/bin/env python3
"""Run coupled VarFlExI/FLOWUnsteady parameter sweeps from one entry point.

Each case is fully self-contained:

* the three per-case configs are written to ``<run_dir>/config/`` (the baseline
  ``config/`` directory is never modified);
* ``run.sh`` is launched with ``VARFLEXI_CONFIG_DIR=<run_dir>/config``;
* ``<run_dir>/run_manifest.yaml`` records the requested updates, the values that
  were actually written (read back from disk), derived quantities, the git
  commit and a unique run id.

The configs are written in the *flat* YAML subset that the fluid's line-based
parser (``fluid/src/FluidConfig.jl``) understands: a top-level block mapping of
scalars and flat scalar lists in flow style.  Nested mappings are rejected.
"""

from __future__ import annotations

import argparse
import copy
import datetime as _dt
import inspect
import math
import os
import re
import runpy
import shutil
import subprocess
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_DIR = REPO_ROOT / "config"
DEFAULT_RESULTS_ROOT = REPO_ROOT / "results" / "parameter_sweeps"
CONFIG_FILES = {
    "fluid": "fluid_params.yaml",
    "solid": "solid_params.yaml",
    "coupling": "coupling_params.yaml",
}
# Keys the runner itself sets in every case (output locations).
RUNNER_KEYS = {
    "fluid": ("save_directory",),
    "solid": ("results_root",),
    "coupling": ("results_root",),
}
# Solver files that define ordinary run_case sweeps (used by --study all).
# time_complexity has its own CLI; mms / tip_displacement are not sweeps.
CASE_SWEEP_STUDIES = ("dt", "dx_dy_solid", "dy_fluid", "pperstep", "crm_rbf")
NON_SWEEP_STUDIES = ("time_complexity", "mms", "tip_displacement")
DRY_RUN_ENV = "VARFLEXI_SWEEP_DRY_RUN"
OVERWRITE_ENV = "VARFLEXI_SWEEP_OVERWRITE"


@dataclass(frozen=True)
class CaseSpec:
    name: str
    fluid_updates: dict[str, Any] | None = None
    solid_updates: dict[str, Any] | None = None
    coupling_updates: dict[str, Any] | None = None


# --------------------------------------------------------------------------
# YAML reading / writing
# --------------------------------------------------------------------------
class ConfigLoader(yaml.SafeLoader):
    """SafeLoader that also reads YAML-1.2 style floats such as ``5.0e9``.

    PyYAML implements YAML 1.1, whose float regex requires a dot and a signed
    exponent, so ``E: 5.0e9`` is loaded as the *string* '5.0e9'.  Re-dumping
    that would write a quoted string into the per-case config.
    """


ConfigLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?(?:[0-9][0-9_]*(?:\.[0-9_]*)?|\.[0-9_]+)[eE][-+]?[0-9]+$"),
    list("-+0123456789."),
)


class FlatConfigDumper(yaml.SafeDumper):
    """Top-level block mapping, scalar lists in flow style.

    This is the subset ``FluidConfig.jl`` parses.  ``yaml.safe_dump`` writes
    lists in block style (``key:`` then ``- v`` lines), which the old Julia
    parser reads as an empty string, and ``default_flow_style=None`` writes a
    scalar-only mapping as one ``{...}`` line; both crash the fluid.
    """


def _represent_flow_list(dumper: yaml.SafeDumper, data: list) -> yaml.Node:
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True)


def _represent_float(dumper: yaml.SafeDumper, data: float) -> yaml.Node:
    if not math.isfinite(data):
        raise ValueError(f"non-finite float {data!r} cannot be written to a flat config")
    text = repr(float(data)).lower()
    if "e" in text:
        mantissa, exponent = text.split("e")
        if "." not in mantissa:
            mantissa += ".0"
        if exponent[0] not in "+-":
            exponent = "+" + exponent
        text = f"{mantissa}e{exponent}"
    elif "." not in text:
        text += ".0"
    return dumper.represent_scalar("tag:yaml.org,2002:float", text)


FlatConfigDumper.add_representer(list, _represent_flow_list)
FlatConfigDumper.add_representer(tuple, _represent_flow_list)
FlatConfigDumper.add_representer(float, _represent_float)


def load_yaml(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.load(handle, Loader=ConfigLoader)  # noqa: S506 - SafeLoader subclass
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return data


def _plain_scalar(value: Any) -> Any:
    """Convert numpy scalars to Python scalars (they have no safe representer)."""
    if hasattr(value, "item") and not isinstance(value, (str, bytes, list, tuple, dict)):
        try:
            return value.item()
        except (TypeError, ValueError):
            return value
    return value


def _check_flat_string(where: str, text: str, in_list: bool) -> None:
    bad = ["#", "\n", "\r", '"', "'"] + ([","] if in_list else [])
    for char in bad:
        if char in text:
            raise ValueError(
                f"{where}: string {text!r} contains {char!r}, which the flat fluid config parser "
                "cannot read back unambiguously"
            )


def normalize_flat_config(data: dict[str, Any], where: str) -> dict[str, Any]:
    """Validate that ``data`` fits the flat config subset and return a plain copy."""
    if not isinstance(data, dict):
        raise ValueError(f"{where}: config must be a mapping")
    out: dict[str, Any] = {}
    for key, value in data.items():
        if not isinstance(key, str) or not key or ":" in key or "#" in key or key != key.strip():
            raise ValueError(f"{where}: invalid key {key!r}")
        value = _plain_scalar(value)
        if isinstance(value, dict):
            raise ValueError(f"{where}: nested mapping under '{key}' is not supported (configs are flat)")
        if isinstance(value, (list, tuple)):
            items = []
            for item in value:
                item = _plain_scalar(item)
                if isinstance(item, (list, tuple, dict)):
                    raise ValueError(f"{where}: '{key}' must be a flat list of scalars")
                if isinstance(item, str):
                    _check_flat_string(f"{where}: '{key}'", item, in_list=True)
                items.append(item)
            value = items
        elif isinstance(value, str):
            _check_flat_string(f"{where}: '{key}'", value, in_list=False)
        elif value is not None and not isinstance(value, (bool, int, float)):
            raise ValueError(f"{where}: unsupported value type {type(value).__name__} for '{key}'")
        out[key] = value
    return out


def dump_yaml(path: Path, data: dict[str, Any]) -> None:
    """Write a flat config and verify it round-trips through ``yaml.safe_load``.

    The Python solid and coupler read configs with plain ``yaml.safe_load``,
    so the round trip is checked with that loader (not ``ConfigLoader``).
    """
    path = Path(path)
    clean = normalize_flat_config(data, str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.dump(
        clean, Dumper=FlatConfigDumper, sort_keys=False, default_flow_style=False, width=4096,
        allow_unicode=False,
    )
    path.write_text(text, encoding="utf-8")
    reloaded = yaml.safe_load(text) or {}
    if reloaded != clean or any(type(reloaded[k]) is not type(clean[k]) for k in clean):
        diff = {k: (clean.get(k), reloaded.get(k)) for k in set(clean) | set(reloaded)
                if clean.get(k) != reloaded.get(k) or type(clean.get(k)) is not type(reloaded.get(k))}
        raise RuntimeError(f"{path}: config does not round-trip through yaml.safe_load: {diff}")


# --------------------------------------------------------------------------
# Case preparation
# --------------------------------------------------------------------------
def apply_update(data: dict[str, Any], key_path: str, value: Any, *, group: str) -> None:
    """Set an existing top-level key.  Unknown or dotted keys raise ``KeyError``.

    Configs are flat and every solver reads only top-level keys, so a dotted
    path such as ``material.E`` or a key that is not in the baseline would
    silently create a value nobody reads.
    """
    if not isinstance(key_path, str) or "." in key_path:
        raise KeyError(f"{group}: nested key '{key_path}' is not supported; configs are flat")
    if key_path not in data:
        raise KeyError(
            f"{group}: unknown key '{key_path}' (not in the baseline {CONFIG_FILES.get(group, group)}); "
            "no solver would read it"
        )
    if isinstance(value, dict):
        raise ValueError(f"{group}: value for '{key_path}' must not be a mapping")
    data[key_path] = value


def sanitize_name(value: Any) -> str:
    text = str(value).strip().replace(" ", "_")
    for char in ("/", "\\", ":", "=", ","):
        text = text.replace(char, "_")
    return text


def relative_to_repo(path: Path) -> str:
    try:
        return str(Path(path).relative_to(REPO_ROOT)).replace(os.sep, "/")
    except ValueError:
        return str(path)


def config_paths(config_dir: Path) -> dict[str, Path]:
    return {key: Path(config_dir) / filename for key, filename in CONFIG_FILES.items()}


def load_configs(config_dir: Path) -> dict[str, dict[str, Any]]:
    configs = {}
    for key, path in config_paths(config_dir).items():
        if not path.exists():
            raise FileNotFoundError(f"Missing baseline config: {path}")
        configs[key] = load_yaml(path)
    return configs


def write_configs(config_dir: Path, configs: dict[str, dict[str, Any]]) -> None:
    for key, filename in CONFIG_FILES.items():
        dump_yaml(Path(config_dir) / filename, configs[key])


def normalize_case_updates(
    fluid_updates: dict[str, Any] | None,
    solid_updates: dict[str, Any] | None,
    coupling_updates: dict[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    return {
        "fluid": dict(fluid_updates or {}),
        "solid": dict(solid_updates or {}),
        "coupling": dict(coupling_updates or {}),
    }


def apply_case_updates(configs: dict[str, dict[str, Any]], updates: dict[str, dict[str, Any]]) -> None:
    for config_key, config_updates in updates.items():
        if config_key not in configs:
            raise KeyError(f"Unknown config group: {config_key}")
        for key_path, value in config_updates.items():
            apply_update(configs[config_key], key_path, value, group=config_key)

    # The fluid aborts at init unless coupling.comm_nspan == fluid.n_span
    # (setup.jl "Spanwise mismatch at init").  Keep them in sync when only one
    # side is swept, and refuse an explicit inconsistent pair.
    fluid_updates = updates.get("fluid", {})
    coupling_updates = updates.get("coupling", {})
    if "n_span" in fluid_updates and "comm_nspan" not in coupling_updates:
        apply_update(configs["coupling"], "comm_nspan", fluid_updates["n_span"], group="coupling")
    if "comm_nspan" in coupling_updates and "n_span" not in fluid_updates:
        apply_update(configs["fluid"], "n_span", coupling_updates["comm_nspan"], group="fluid")
    n_span = configs["fluid"].get("n_span")
    comm_nspan = configs["coupling"].get("comm_nspan")
    if n_span is not None and comm_nspan is not None and int(n_span) != int(comm_nspan):
        raise ValueError(f"fluid n_span={n_span} differs from coupling comm_nspan={comm_nspan}; the fluid would abort")


def derived_quantities(configs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Quantities that a sweep changes implicitly (see AUDIT F17)."""
    fluid, solid, coupling = configs["fluid"], configs["solid"], configs["coupling"]
    out: dict[str, Any] = {}
    try:
        total_time = float(coupling["total_time"])
        n_steps = int(coupling["n_steps"])
        dt = total_time / n_steps
        out["dt_s"] = dt
        vinf = float(fluid["vinf"])
        p = max(int(fluid.get("particles_per_step", 1)), 1)
        lam = float(fluid.get("lambda_vpm", float("nan")))
        # setup.jl: sigma_vpm_overwrite = lambda_vpm * |Vinf| * dt / max(p, 1)
        out["particle_release_spacing_m"] = vinf * dt / p
        out["sigma_vpm_m"] = lam * vinf * dt / p
        root_chord = float(solid["root_chord"])
        tip_chord = float(solid.get("tip_chord", root_chord))
        c_ref = 0.5 * (root_chord + tip_chord)
        out["c_ref_m"] = c_ref
        out["sigma_vpm_over_c_ref"] = out["sigma_vpm_m"] / c_ref
        nu = float(fluid["nu"])
        out["reynolds_c_ref"] = vinf * c_ref / nu if nu > 0 else float("nan")
        out["n_span"] = int(fluid["n_span"])
        out["solid_mesh_nx_ny"] = [int(solid["nx"]), int(solid["ny"])]
        nx, ny = int(solid["nx"]), int(solid["ny"])
        # 5 P2 fields on an nx x ny crossed mesh: dim V = 5 (2nx+1)(2ny+1)
        out["n_structural_dof_formula"] = 5 * (2 * nx + 1) * (2 * ny + 1)
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        out["derived_error"] = f"{type(exc).__name__}: {exc}"
    return out


def git_state() -> dict[str, Any]:
    def _git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False
        ).stdout.strip()

    commit = _git("rev-parse", "HEAD")
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
    return {"commit": commit or "unknown", "dirty_worktree": dirty}


def realised_values(run_config_dir: Path, updates: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Read the written per-case configs back with plain yaml.safe_load."""
    out: dict[str, dict[str, Any]] = {}
    for group, filename in CONFIG_FILES.items():
        written = yaml.safe_load((run_config_dir / filename).read_text(encoding="utf-8")) or {}
        keys = list(updates.get(group, {}))
        keys += [k for k in RUNNER_KEYS[group] if k not in keys]
        if group == "fluid":
            keys += [k for k in ("n_span",) if k not in keys]
        if group == "coupling":
            keys += [k for k in ("comm_nspan", "total_time", "n_steps") if k not in keys]
        out[group] = {key: written.get(key) for key in keys}
        for key, requested in updates.get(group, {}).items():
            if written.get(key) != requested:
                raise RuntimeError(
                    f"{group}.{key}: requested {requested!r} but the written config holds {written.get(key)!r}"
                )
    return out


def write_manifest(run_dir: Path, manifest: dict[str, Any]) -> None:
    with (run_dir / "run_manifest.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(manifest, handle, sort_keys=False)


def infer_study_name() -> str:
    run_case_path = Path(__file__).resolve()
    for frame in inspect.stack()[1:]:
        caller = Path(frame.filename).resolve()
        if caller != run_case_path:
            return caller.stem
    return "manual"


def run_and_tee(command: list[str], cwd: Path, log_path: Path, env: dict[str, str] | None = None) -> None:
    with log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log_handle.write(line)
        returncode = process.wait()

    if returncode != 0:
        raise subprocess.CalledProcessError(returncode, command)


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def prepare_run_dir(run_dir: Path, overwrite: bool) -> None:
    """Refuse to mix a new run with files from an earlier run (AUDIT F52)."""
    if run_dir.exists() and any(run_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"{run_dir} already contains a previous run. Pass --overwrite (or overwrite=True) "
                "to delete it, or choose another --results-root."
            )
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)


def prepare_case(
    case_name: str,
    updates: dict[str, dict[str, Any]],
    *,
    study_name: str,
    config_dir: Path,
    run_dir: Path,
    notes: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], Path]:
    """Write the per-case configs and manifest; return (configs, manifest, run_config_dir)."""
    run_results_dir = run_dir / "results"
    run_config_dir = run_dir / "config"
    run_results_dir.mkdir(parents=True, exist_ok=True)

    baseline_configs = load_configs(config_dir)
    configs_to_run = copy.deepcopy(baseline_configs)
    apply_case_updates(configs_to_run, updates)

    apply_update(configs_to_run["fluid"], "save_directory", str(run_results_dir / "fluid"), group="fluid")
    apply_update(configs_to_run["solid"], "results_root", str(run_results_dir), group="solid")
    apply_update(configs_to_run["coupling"], "results_root", str(run_results_dir), group="coupling")

    write_configs(run_config_dir, configs_to_run)

    manifest: dict[str, Any] = {
        "run_id": uuid.uuid4().hex,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "study_name": study_name,
        "case_name": case_name,
        "run_dir": str(run_dir),
        "baseline_config_dir": str(config_dir),
        "run_config_dir": str(run_config_dir),
        "launch": {"command": ["bash", "run.sh"], "env": {"VARFLEXI_CONFIG_DIR": str(run_config_dir)}},
        "git": git_state(),
        "updates": updates,
        "realised": realised_values(run_config_dir, updates),
        "derived": derived_quantities(configs_to_run),
        "status": "prepared",
    }
    if notes:
        manifest["notes"] = notes
    write_manifest(run_dir, manifest)
    return configs_to_run, manifest, run_config_dir


def run_case(
    case_name: str,
    fluid_updates: dict[str, Any] | None = None,
    solid_updates: dict[str, Any] | None = None,
    coupling_updates: dict[str, Any] | None = None,
    *,
    study_name: str | None = None,
    config_dir: Path | str | None = None,
    results_root: Path | str | None = None,
    dry_run: bool | None = None,
    overwrite: bool | None = None,
    notes: dict[str, Any] | None = None,
) -> Path:
    """Prepare one case in its own directory and (unless dry_run) launch run.sh on it.

    ``dry_run``/``overwrite``/``config_dir``/``results_root`` default to the
    values given on the command line of the calling sweep (see ``sweep_cli``).
    """
    opts = _SWEEP_OPTIONS
    config_dir = Path(config_dir or opts["config_dir"]).expanduser().resolve()
    results_root = Path(results_root or opts["results_root"]).expanduser().resolve()
    dry_run = opts["dry_run"] if dry_run is None else dry_run
    overwrite = opts["overwrite"] if overwrite is None else overwrite
    study_name = study_name or infer_study_name()
    run_dir = results_root / sanitize_name(study_name) / sanitize_name(case_name)

    updates = normalize_case_updates(fluid_updates, solid_updates, coupling_updates)
    prepare_run_dir(run_dir, overwrite)
    _, manifest, run_config_dir = prepare_case(
        case_name, updates, study_name=study_name, config_dir=config_dir, run_dir=run_dir, notes=notes
    )
    if dry_run:
        manifest["status"] = "dry_run"
        write_manifest(run_dir, manifest)
        print(f"[{study_name}] dry run: wrote configs + manifest for {case_name}: {run_dir}")
        return run_dir

    print(f"[{study_name}] prepared {case_name}: {run_dir}")
    env = {**os.environ, "VARFLEXI_CONFIG_DIR": str(run_config_dir)}
    try:
        run_and_tee(["bash", "run.sh"], REPO_ROOT, run_dir / "run.log", env=env)
    except subprocess.CalledProcessError as exc:
        manifest["status"] = "failed"
        manifest["returncode"] = exc.returncode
        write_manifest(run_dir, manifest)
        print(f"[{study_name}] failed {case_name}; see {run_dir / 'run.log'}", file=sys.stderr)
        raise
    manifest["status"] = "completed"
    manifest["completed_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    write_manifest(run_dir, manifest)
    print(f"[{study_name}] completed {case_name}")
    return run_dir


# --------------------------------------------------------------------------
# Command line shared by the solver/validation sweep files
# --------------------------------------------------------------------------
_SWEEP_OPTIONS: dict[str, Any] = {
    "config_dir": DEFAULT_CONFIG_DIR,
    "results_root": DEFAULT_RESULTS_ROOT,
    "dry_run": _env_flag(DRY_RUN_ENV),
    "overwrite": _env_flag(OVERWRITE_ENV),
}


def baseline_configs() -> dict[str, dict[str, Any]]:
    """The baseline configs the current sweep reads (``--config-dir``)."""
    return load_configs(Path(_SWEEP_OPTIONS["config_dir"]).expanduser().resolve())


def add_sweep_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config-dir", default=str(DEFAULT_CONFIG_DIR), help="baseline config directory (read only)")
    parser.add_argument("--results-root", default=str(DEFAULT_RESULTS_ROOT), help="root folder for sweep results")
    parser.add_argument("--dry-run", action="store_true", help="write per-case configs + manifest only; do not launch run.sh")
    parser.add_argument("--overwrite", action="store_true", help="delete an existing case directory instead of refusing")


def sweep_cli(description: str | None = None, argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the common sweep options and make them the run_case defaults."""
    parser = argparse.ArgumentParser(description=description)
    add_sweep_arguments(parser)
    args = parser.parse_args(argv)
    _SWEEP_OPTIONS.update(
        config_dir=Path(args.config_dir),
        results_root=Path(args.results_root),
        dry_run=bool(args.dry_run or _env_flag(DRY_RUN_ENV)),
        overwrite=bool(args.overwrite or _env_flag(OVERWRITE_ENV)),
    )
    return args


# --------------------------------------------------------------------------
# Sweep files (YAML)
# --------------------------------------------------------------------------
def discover_sweep_file(repo_root: Path, explicit: str | None) -> Path | None:
    if explicit:
        return Path(explicit).expanduser().resolve()

    candidates = [
        repo_root / "scripts" / "sweep_params.yaml",
        repo_root / "scripts" / "params.yaml",
        repo_root / "scripts" / "param_sweep.yaml",
        repo_root / "scripts" / "run_params.yaml",
    ]
    return next((candidate for candidate in candidates if candidate.exists()), None)


def parse_sweep_spec(raw_spec: Any) -> list[CaseSpec]:
    from itertools import product

    if raw_spec is None:
        return []

    if isinstance(raw_spec, dict) and "cases" in raw_spec:
        raw_cases = raw_spec["cases"]
        if not isinstance(raw_cases, list):
            raise ValueError("'cases' must be a list")
        return [
            CaseSpec(
                name=str(case["name"]),
                fluid_updates=case.get("fluid_updates") or case.get("fluid") or {},
                solid_updates=case.get("solid_updates") or case.get("solid") or {},
                coupling_updates=case.get("coupling_updates") or case.get("coupling") or {},
            )
            for case in raw_cases
        ]

    if isinstance(raw_spec, dict) and "params" in raw_spec:
        params = raw_spec["params"]
        if not isinstance(params, dict):
            raise ValueError("'params' must map config groups to update dictionaries")

        groups: list[dict[str, dict[str, Any]]] = [{"fluid": {}, "solid": {}, "coupling": {}}]
        for group_name, updates in params.items():
            if group_name not in groups[0]:
                raise ValueError(f"Unknown parameter group '{group_name}'. Use fluid, solid, or coupling.")
            if not isinstance(updates, dict):
                raise ValueError(f"Parameter group '{group_name}' must be a dictionary")

            keys = list(updates.keys())
            values = [value if isinstance(value, list) else [value] for value in updates.values()]
            next_groups: list[dict[str, dict[str, Any]]] = []
            for existing in groups:
                for combination in product(*values):
                    candidate = copy.deepcopy(existing)
                    for key, value in zip(keys, combination):
                        candidate[group_name][str(key)] = value
                    next_groups.append(candidate)
            groups = next_groups

        cases = []
        for index, updates in enumerate(groups, start=1):
            label_parts = []
            for group_name, group_updates in updates.items():
                for key, value in group_updates.items():
                    label_parts.append(f"{group_name}_{key}_{sanitize_name(value)}")
            name = f"case_{index:03d}_{'_'.join(label_parts)}" if label_parts else f"case_{index:03d}"
            cases.append(
                CaseSpec(
                    name=name,
                    fluid_updates=updates["fluid"],
                    solid_updates=updates["solid"],
                    coupling_updates=updates["coupling"],
                )
            )
        return cases

    raise ValueError("Sweep YAML must contain either 'cases' or 'params'")


def solver_studies() -> dict[str, Path]:
    solver_dir = REPO_ROOT / "scripts" / "solver"
    return {
        path.stem: path
        for path in sorted(solver_dir.glob("*.py"))
        if not path.name.startswith("_")
    }


def run_solver_file(path: Path, forwarded: list[str]) -> None:
    """Run a sweep file as __main__ with only the common sweep options in argv."""
    saved_argv = sys.argv
    sys.argv = [str(path), *forwarded]
    try:
        runpy.run_path(str(path), run_name="__main__")
    finally:
        sys.argv = saved_argv


def main() -> None:
    studies = solver_studies()
    parser = argparse.ArgumentParser(description="Run coupled solver parameter sweeps")
    parser.add_argument(
        "--study",
        default=None,
        choices=["all", *studies.keys()],
        help=(
            "Sweep file to run from scripts/solver/. 'all' runs "
            + ", ".join(CASE_SWEEP_STUDIES)
            + " (time_complexity has its own CLI: run scripts/solver/time_complexity.py directly)."
        ),
    )
    add_sweep_arguments(parser)
    parser.add_argument("--sweep-file", default=None, help="Optional YAML file with custom cases or params")
    parser.add_argument("--list-studies", action="store_true", help="Print available sweep files and exit")
    args = parser.parse_args()

    if args.list_studies:
        for name, path in studies.items():
            kind = "sweep" if name in CASE_SWEEP_STUDIES else "not a run_case sweep"
            print(f"{name}: {relative_to_repo(path)} ({kind})")
        return

    forwarded = ["--config-dir", str(args.config_dir), "--results-root", str(args.results_root)]
    if args.dry_run:
        forwarded.append("--dry-run")
    if args.overwrite:
        forwarded.append("--overwrite")

    sweep_file = discover_sweep_file(REPO_ROOT, args.sweep_file) if args.sweep_file else None
    if sweep_file:
        sweep_cli(argv=forwarded)
        cases = parse_sweep_spec(load_yaml(sweep_file))
        if not cases:
            raise ValueError(f"No cases found in sweep file: {sweep_file}")
        for case in cases:
            run_case(
                case.name,
                case.fluid_updates,
                case.solid_updates,
                case.coupling_updates,
                study_name=sweep_file.stem,
            )
        return

    if args.study is None:
        parser.print_help()
        print("\nChoose a solver file with --study, or run the file directly, for example:")
        print("  python3 scripts/solver/dx_dy_solid.py --dry-run")
        return

    if args.study == "all":
        for name in CASE_SWEEP_STUDIES:
            run_solver_file(studies[name], forwarded)
        return

    if args.study == "time_complexity":
        parser.error("time_complexity has its own options; run scripts/solver/time_complexity.py directly")
    run_solver_file(studies[args.study], forwarded)


if __name__ == "__main__":
    main()

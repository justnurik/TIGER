"""Config-driven experiment runner with GPU job pooling and CLI overrides.

Examples:
    python run.py --group beauty_sasrec --gpus 0 1 --slots 6
    python run.py --config configs/beauty_tiger.yaml --only loo_tiger_base --override steps=2000 eval_every=1000
    python run.py --group beauty_h5 --dry-run
    python run.py prep | sasrec | tiger | h5 | bench | yambda | all
"""
import argparse
import itertools
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

PY = [sys.executable, "-m"]
LOGS = Path("logs")
CONFIGS_DIR = Path("configs")

GROUP_ALIASES = {
    "prep": ["beauty_prep"],
    "sasrec": ["beauty_sasrec"],
    "tiger": ["beauty_tiger"],
    "h5": ["beauty_h5"],
    "bench": ["scale_bench"],
    "yambda": ["yambda_50m"],
    "all": ["beauty_prep", "beauty_sasrec", "beauty_tiger", "beauty_h5", "scale_bench"],
}


def parse_override(raw: str) -> tuple[str, object]:
    if "=" not in raw:
        raise ValueError(f"Expected key=value override, got: {raw!r}")
    key, val = raw.split("=", 1)
    return key.strip(), yaml.safe_load(val)


def resolve_context(cfg: dict, cli_dataset: str | None) -> dict[str, str]:
    ctx: dict[str, str] = {}
    if "dataset" in cfg:
        ctx["dataset"] = cli_dataset or str(cfg["dataset"])
    elif cli_dataset:
        ctx["dataset"] = cli_dataset
    if "raw_dir" in cfg:
        ctx["raw_dir"] = str(cfg["raw_dir"])
    return ctx


def _resolve_dynamic_placeholders(value: str, ctx: dict[str, str]) -> str:
    if "{best_loo_sasrec_items}" in value and "best_loo_sasrec_items" not in ctx:
        from tigerrec.eval.table import best

        loo_best = best("loo")
        best_name = loo_best["loo_sasrec"]["name"] if "loo_sasrec" in loo_best else "loo_sasrec"
        ctx["best_loo_sasrec_items"] = f"ckpt/{best_name}_items.npy"
    return value.format(**ctx)


def expand_grid(grid: dict | None) -> list[dict]:
    if not grid:
        return [{}]
    keys = list(grid.keys())
    value_lists = [grid[k] for k in keys]
    combos = []
    for prod in itertools.product(*value_lists):
        row: dict = {}
        for k, v in zip(keys, prod):
            if isinstance(v, dict):
                row.update(v)
            else:
                row[k] = v
        combos.append(row)
    return combos


def params_to_cli(params: dict) -> list[str]:
    cli: list[str] = []
    for key, val in params.items():
        if key.startswith("_") or val is None or val is False:
            continue
        flag = f"--{key}"
        if val is True:
            cli.append(flag)
        elif isinstance(val, list):
            cli.append(flag)
            cli.extend(str(item) for item in val)
        else:
            cli.extend([flag, str(val)])
    return cli


def build_jobs(
    cfg: dict,
    cli_dataset: str | None = None,
    only: list[str] | None = None,
    overrides: dict | None = None,
) -> list[dict]:
    """Expand a YAML experiment group config into executable phases with job lists."""
    base_ctx = resolve_context(cfg, cli_dataset)
    defaults = dict(cfg.get("defaults", {}))
    default_module = defaults.pop("module", None)
    default_subcmd = defaults.pop("subcommand", None)
    overrides = overrides or {}

    raw_phases = cfg.get("phases")
    if raw_phases is None and "experiments" in cfg:
        raw_phases = [{"name": cfg.get("group", "default"), "experiments": cfg["experiments"]}]
    elif raw_phases is None and "stages" in cfg:
        raw_phases = [{"name": cfg.get("group", "prep"), "sequential": True, "experiments": cfg["stages"]}]
    else:
        raw_phases = raw_phases or []

    phases_out = []
    for phase in raw_phases:
        jobs = []
        for spec in phase.get("experiments", []):
            module = spec.get("module", default_module)
            if not module:
                raise ValueError(f"Experiment {spec.get('name')} is missing 'module'")

            for combo in expand_grid(spec.get("grid")):
                ctx = {**base_ctx, **{k: str(v) for k, v in combo.items()}}
                name = spec["name"].format(**ctx)
                if only and not any(pat in name for pat in only):
                    continue

                result_path = spec.get("result") or spec.get("skip_if_exists")
                if result_path:
                    result_path = _resolve_dynamic_placeholders(result_path, ctx)

                if "args" in spec:
                    cmd = [module, *[str(a).format(**ctx) for a in spec["args"]]]
                else:
                    positional = [str(x).format(**ctx) for x in spec.get("positional", [])]
                    if not positional and default_subcmd:
                        positional = [default_subcmd]
                    subcmd = positional[0] if positional else ""
                    apply_defaults = subcmd in ("sasrec", "tiger", "tiger-dec")
                    merged = dict(defaults) if apply_defaults else {}
                    merged.update({k: v for k, v in combo.items() if not k.startswith("_")})
                    merged.update(spec.get("params", {}))
                    if apply_defaults:
                        merged.update(overrides)
                    resolved = {
                        k: (_resolve_dynamic_placeholders(v, ctx) if isinstance(v, str) else v)
                        for k, v in merged.items()
                    }
                    cmd = [module, *positional, *params_to_cli(resolved)]

                jobs.append({"name": name, "result": result_path, "cmd": cmd})

        phases_out.append({
            "name": phase.get("name", "phase"),
            "sequential": bool(phase.get("sequential", False)),
            "slots": phase.get("slots"),
            "gpus_limit": phase.get("gpus_limit"),
            "jobs": jobs,
        })
    return phases_out


def pool(jobs: list[dict], gpus: list[int], slots: int, force: bool = False) -> None:
    """Run jobs across `gpus` with `slots` concurrent jobs per GPU."""
    LOGS.mkdir(exist_ok=True)
    todo = jobs if force else [j for j in jobs if not (j["result"] and Path(j["result"]).exists())]
    print(f"запусков: {len(todo)}, уже готово: {len(jobs) - len(todo)}", flush=True)

    free_gpus = [gpu for _ in range(slots) for gpu in gpus]
    running: list[tuple[str, int, subprocess.Popen, float, object]] = []
    failed: list[str] = []

    while todo or running:
        while todo and free_gpus:
            job = todo.pop(0)
            gpu = free_gpus.pop(0)
            log_fh = open(LOGS / f"{job['name']}.log", "w", encoding="utf-8")
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1"}
            proc = subprocess.Popen(PY + job["cmd"], stdout=log_fh, stderr=subprocess.STDOUT, env=env)
            running.append((job["name"], gpu, proc, time.time(), log_fh))
            print(f"[gpu {gpu}] старт {job['name']}", flush=True)

        time.sleep(2)
        for item in list(running):
            name, gpu, proc, t0, log_fh = item
            if proc.poll() is not None:
                running.remove(item)
                log_fh.close()
                free_gpus.append(gpu)
                ok = proc.returncode == 0
                if not ok:
                    failed.append(name)
                elapsed_min = (time.time() - t0) / 60.0
                print(f"[gpu {gpu}] {'готово' if ok else 'ОШИБКА'} {name} за {elapsed_min:.1f} мин", flush=True)

    if failed:
        sys.exit(f"упали: {failed}, смотри logs/")


def run_config(
    cfg_path: Path,
    gpus: list[int],
    slots: int,
    dataset: str | None = None,
    only: list[str] | None = None,
    overrides: dict | None = None,
    dry_run: bool = False,
    force: bool = False,
) -> None:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    phases = build_jobs(cfg, cli_dataset=dataset, only=only, overrides=overrides)
    no_skip = force or bool(overrides)
    for phase in phases:
        jobs = phase["jobs"]
        if not jobs:
            continue
        print(f"\n=== [{cfg.get('group', cfg_path.stem)}] phase: {phase['name']} ({len(jobs)} jobs) ===", flush=True)
        if dry_run:
            for job in jobs:
                skip = " [SKIP exists]" if not no_skip and job["result"] and Path(job["result"]).exists() else ""
                print(f"  {job['name']}{skip}: python -m {' '.join(job['cmd'])}")
            continue
        if phase["sequential"]:
            for job in jobs:
                if not no_skip and job["result"] and Path(job["result"]).exists():
                    print(f"skip {job['name']} ({job['result']} exists)", flush=True)
                    continue
                print("$", *PY, *job["cmd"], flush=True)
                subprocess.run(PY + job["cmd"], check=True)
        else:
            phase_gpus = gpus[:phase["gpus_limit"]] if phase["gpus_limit"] else gpus
            phase_slots = phase["slots"] if phase["slots"] is not None else slots
            pool(jobs, phase_gpus, phase_slots, force=no_skip)


def resolve_config_paths(args) -> list[Path]:
    if args.config:
        return [Path(p) for p in args.config]
    if args.group:
        names = GROUP_ALIASES.get(args.group, [args.group])
        return [CONFIGS_DIR / f"{name}.yaml" for name in names]
    if args.stage:
        names = GROUP_ALIASES[args.stage]
        return [CONFIGS_DIR / f"{name}.yaml" for name in names]
    raise SystemExit("Specify a stage (prep|sasrec|tiger|h5|bench|yambda|all), --group, or --config.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", nargs="?", choices=list(GROUP_ALIASES.keys()))
    parser.add_argument("--group", help="experiment group name from configs/<group>.yaml")
    parser.add_argument("--config", nargs="+", help="explicit YAML config path(s)")
    parser.add_argument("--data", default=None, help="override dataset path")
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--slots", type=int, default=3, help="concurrent jobs per GPU")
    parser.add_argument("--only", nargs="+", help="run only jobs whose name contains any of these substrings")
    parser.add_argument("--override", nargs="+", default=[], help="override model params, e.g. steps=2000 lr=0.001")
    parser.add_argument("--dry-run", action="store_true", help="print commands without executing")
    parser.add_argument("--force", action="store_true", help="run even if result file already exists")
    args = parser.parse_args()

    overrides = dict(parse_override(item) for item in args.override)
    cfg_paths = resolve_config_paths(args)
    for path in cfg_paths:
        run_config(path, args.gpus, args.slots, args.data, args.only, overrides, args.dry_run, args.force)

    if not args.dry_run and args.stage not in ("prep", "yambda"):
        for split in ("loo", "temporal"):
            if list(Path("results").glob(f"{split}_*.json")):
                print(f"\n## {split}", flush=True)
                subprocess.run(PY + ["tigerrec.cli", "table", split])


if __name__ == "__main__":
    main()

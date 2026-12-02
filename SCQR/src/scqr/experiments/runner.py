"""Reproducible experiment runner.

Experiment YAML schema::

    experiment:
      name: pairs_benchmark          # result directory prefix
      base_config: default.yaml      # SCQR configuration (relative to this file)
      master_seed: 2024              # all run seeds derive from it
      runs: 50                       # independent runs per sweep point
      methods: [static, global, scqr]
      mode: routing_plus_schedule    # any execution mode
      results_dir: ../results        # relative to this file
      save_traces: true              # per-run JSON/CSV traces (operations, events)
      save_figures: false
      workload:
        name: communication_pairs
        params: {num_qubits: 16, num_pairs: 50}
        stream: {jobs: 10, arrival_rate: 0.01}   # optional: Poisson stream of such jobs
      # ...or your own circuits instead of a generator:
      # workload:
      #   files: [examples/circuits, my_circuits/*.qasm, examples/multi_circuits.py]
      #   together: false        # true: all circuits as concurrent jobs on one shared system
      #   arrival_gap: 0         # with together: arrival spacing
      sweep:                         # cartesian product; keys are config paths or workload.<param>
        qpus.count: [4, 6]
        workload.num_pairs: [25, 50]

Reproducibility: run ``i`` of every sweep point uses the seed
``SeedManager(master_seed).child(f"run{i}").master_seed``; the topology (when
random), the workload circuit and the initial partition all derive from it, so
all methods of a run see identical inputs and the same run index sees the same
workload at every sweep point that does not change it. The resolved
configuration and every seed are written next to the results.

One invocation creates exactly one directory: ``<results_dir>/<name>_<timestamp>``.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import yaml

from scqr.config import SCQRConfig
from scqr.engine import POLICIES, SCQREngine
from scqr.errors import ConfigurationError
from scqr.experiments.workloads import build_workload, load_circuits
from scqr.result import SCQRResult
from scqr.scheduling.stream import Job
from scqr.logging_utils import configure_logging, get_logger
from scqr.seeding import SeedManager

LOG = get_logger("experiments")

_SCALAR = (int, float, str, bool, type(None))


@dataclass
class ExperimentConfig:
    name: str
    base_config: SCQRConfig
    master_seed: int = 2024
    runs: int = 50
    methods: list[str] = field(default_factory=lambda: ["static", "global", "scqr"])
    mode: str = "routing_plus_schedule"
    results_dir: str = "results"
    save_traces: bool = True
    save_figures: bool = False
    workload: dict[str, Any] = field(default_factory=lambda: {"name": "communication_pairs", "params": {}})
    sweep: dict[str, list[Any]] = field(default_factory=dict)
    source_path: str | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        from scqr.paths import not_found_message, resolve
        found = resolve(path)
        if found is None:
            raise ConfigurationError(not_found_message("experiment file", path))
        path = found
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls.from_dict(data, base_dir=path.parent, source_path=str(path))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], base_dir: Path | None = None,
                  source_path: str | None = None) -> "ExperimentConfig":
        exp = dict(data.get("experiment", data))
        allowed = {"name", "base_config", "master_seed", "runs", "methods", "mode", "results_dir", "save_traces",
                   "save_figures", "workload", "sweep", "config_overrides"}
        unknown = set(exp) - allowed
        if unknown:
            raise ConfigurationError(f"experiment: unknown key(s) {sorted(unknown)}")
        base_dir = base_dir or Path(".")
        base = exp.get("base_config")
        if base is None:
            cfg = SCQRConfig()
        elif isinstance(base, Mapping):
            cfg = SCQRConfig.from_dict(base)
        else:
            p = Path(base)
            cfg = SCQRConfig.from_yaml(p if p.is_absolute() or p.exists() else base_dir / p)
        if exp.get("config_overrides"):
            cfg = cfg.with_overrides(exp["config_overrides"])
        results_dir = Path(exp.get("results_dir", "results"))
        if not results_dir.is_absolute() and source_path is not None:
            results_dir = (base_dir / results_dir).resolve()
        workload = dict(exp.get("workload", {"name": "communication_pairs", "params": {}}))
        if "files" in workload:   # circuit paths are relative to the experiment file (like base_config)
            files = workload["files"] if isinstance(workload["files"], list) else [workload["files"]]
            workload["files"] = [str(f) if Path(str(f)).is_absolute() or source_path is None
                                 else str((base_dir / str(f)))
                                 for f in files]
        out = cls(name=str(exp.get("name", "experiment")), base_config=cfg,
                  master_seed=int(exp.get("master_seed", 2024)), runs=int(exp.get("runs", 50)),
                  methods=list(exp.get("methods", ["static", "global", "scqr"])),
                  mode=str(exp.get("mode", "routing_plus_schedule")), results_dir=str(results_dir),
                  save_traces=bool(exp.get("save_traces", True)), save_figures=bool(exp.get("save_figures", False)),
                  workload=workload,
                  sweep={k: list(v) for k, v in (exp.get("sweep") or {}).items()}, source_path=source_path)
        out.validate()
        return out

    def validate(self) -> None:
        if self.runs < 1:
            raise ConfigurationError("experiment.runs must be >= 1")
        bad = [m for m in self.methods if m not in POLICIES]
        if bad or not self.methods:
            raise ConfigurationError(f"experiment.methods must be a non-empty subset of {sorted(POLICIES)}")
        allowed = {"name", "params", "stream", "files", "together", "arrival_gap", "recursive"}
        if set(self.workload) - allowed:
            raise ConfigurationError(f"experiment.workload: unknown keys {sorted(set(self.workload) - allowed)}")
        if ("name" in self.workload) == ("files" in self.workload):
            raise ConfigurationError("experiment.workload needs exactly one of 'name' (generator) or 'files' "
                                     "(circuit files / folders / globs)")
        if "files" in self.workload:
            if self.workload.get("stream") or self.workload.get("params"):
                raise ConfigurationError("experiment.workload.files cannot be combined with params / stream")
            if self.workload.get("together") and self.mode in ("routing_only", "runtime_simulation"):
                raise ConfigurationError(f"mode {self.mode} is not available with workload.together")
            if any(k.startswith("workload.") for k in self.sweep):
                raise ConfigurationError("workload.* sweep keys need a generator workload ('name')")
        st = self.workload.get("stream")
        if st is not None and ("arrival_rate" not in st or set(st) - {"jobs", "arrival_rate"}):
            raise ConfigurationError("experiment.workload.stream needs arrival_rate (and optionally jobs)")
        if st is not None and self.mode in ("routing_only", "runtime_simulation"):
            raise ConfigurationError(f"mode {self.mode} is not available for streaming experiments")
        for key, values in self.sweep.items():
            if not values:
                raise ConfigurationError(f"experiment.sweep.{key} must list at least one value")
            if key.startswith("workload.stream.") and not self.workload.get("stream"):
                raise ConfigurationError(f"experiment.sweep.{key} needs experiment.workload.stream")
            if not key.startswith("workload."):
                self.base_config.with_overrides({key: values[0]})  # raises on unknown paths

    def points(self) -> list[dict[str, Any]]:
        if not self.sweep:
            return [{}]
        keys = sorted(self.sweep)
        return [dict(zip(keys, combo)) for combo in itertools.product(*(self.sweep[k] for k in keys))]

    def to_dict(self) -> dict[str, Any]:
        return {"experiment": {"name": self.name, "master_seed": self.master_seed, "runs": self.runs,
                               "methods": self.methods, "mode": self.mode, "results_dir": self.results_dir,
                               "save_traces": self.save_traces, "save_figures": self.save_figures,
                               "workload": self.workload, "sweep": self.sweep,
                               "source_path": self.source_path},
                "base_config": self.base_config.to_dict()}


class ExperimentRunner:
    def __init__(self, cfg: ExperimentConfig) -> None:
        self.cfg = cfg

    def run(self, output_dir: str | Path | None = None, progress: bool = True) -> Path:
        cfg = self.cfg
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out = Path(output_dir) if output_dir else Path(cfg.results_dir) / f"{cfg.name}_{stamp}"
        if out.exists() and any(out.iterdir()):
            raise ConfigurationError(f"output directory {out} already exists and is not empty")
        out.mkdir(parents=True, exist_ok=True)
        configure_logging(cfg.base_config.output.log_level, out / "experiment_log.jsonl")
        (out / "experiment.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")

        master = SeedManager(cfg.master_seed)
        run_seeds = [master.child(f"run{i}").master_seed for i in range(cfg.runs)]
        (out / "seeds.json").write_text(json.dumps({"master_seed": cfg.master_seed, "run_seeds": run_seeds,
                                                    "derivation": "SeedManager(master_seed).child('run<i>')"},
                                                   indent=2), encoding="utf-8")
        rows: list[dict[str, Any]] = []
        files = (load_circuits(cfg.workload["files"], recursive=bool(cfg.workload.get("recursive")))
                 if cfg.workload.get("files") else None)
        points = cfg.points()
        total = len(points) * cfg.runs
        t_start = time.perf_counter()
        for p_idx, point in enumerate(points):
            cfg_over = {k: v for k, v in point.items() if not k.startswith("workload.")}
            wl_over = {k.split(".", 1)[1]: v for k, v in point.items()
                       if k.startswith("workload.") and not k.startswith("workload.stream.")}
            stream_over = {k.split(".", 2)[2]: v for k, v in point.items() if k.startswith("workload.stream.")}
            for i, seed in enumerate(run_seeds):
                run_cfg = cfg.base_config.with_overrides({**cfg_over, "simulation.seed": seed,
                                                          "simulation.mode": cfg.mode})
                seeds = SeedManager(seed)
                params = {**cfg.workload.get("params", {}), **wl_over}
                stream = {**cfg.workload["stream"], **stream_over} if cfg.workload.get("stream") else None
                engine = SCQREngine(run_cfg)
                units: list[tuple[str, dict]] = []      # (circuit label, {method: result})
                base_row = {"point": p_idx, "run": i, "seed": seed, **point}
                try:
                    if files is not None and cfg.workload.get("together"):
                        gap = float(cfg.workload.get("arrival_gap", 0.0))
                        jobs = [Job(k, k * gap, c.workload, c.name) for k, c in enumerate(files)]
                        units.append(("together", engine.compare_stream(jobs, policies=cfg.methods)))
                    elif files is not None:
                        for c in files:   # one failing circuit does not stop the others
                            try:
                                units.append((c.name, engine.compare(c.workload, policies=cfg.methods)))
                            except Exception as exc:
                                LOG.error(f"point {p_idx} run {i} circuit {c.name} failed: {exc}")
                                rows.append({**base_row, "circuit": c.name, "method": "*",
                                             "status": f"error: {exc}"})
                    elif stream:  # streaming workload: Poisson job arrivals (seeded per run)
                        jobs = engine.generate_jobs(int(stream.get("jobs", 10)), float(stream["arrival_rate"]),
                                                    cfg.workload["name"], params)
                        units.append((cfg.workload["name"], engine.compare_stream(jobs, policies=cfg.methods)))
                    else:
                        circuit = build_workload(cfg.workload["name"], seeds.generator("workload"), **params)
                        units.append((cfg.workload["name"], engine.compare(circuit, policies=cfg.methods)))
                except Exception as exc:  # recorded, never silently dropped
                    LOG.error(f"point {p_idx} run {i} failed: {exc}")
                    rows.append({**base_row, "circuit": "*", "method": "*", "status": f"error: {exc}"})
                for label, results in units:
                    for method, res in results.items():
                        row = {**base_row, "circuit": label, "method": method, "status": "ok"}
                        row.update({k: v for k, v in res.metrics.items() if isinstance(v, _SCALAR)})
                        rows.append(row)
                        sub = out / "traces" / f"point{p_idx:02d}" / f"run{i:03d}"
                        if len(units) > 1:
                            sub = sub / "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in label)
                        if cfg.save_traces:
                            res.save(sub, prefix=method)
                        if cfg.save_figures and i == 0 and isinstance(res, SCQRResult):
                            from scqr.viz.plots import plot_result_figures
                            plot_result_figures(res, out / "figures" / f"point{p_idx:02d}" / label / method)
                done = p_idx * cfg.runs + i + 1
                if progress:
                    print(f"[{done}/{total}] point {p_idx} {point} run {i} seed {seed} done "
                          f"({time.perf_counter() - t_start:.1f}s)", file=sys.stderr, flush=True)
        runs = pd.DataFrame(rows)
        runs.to_csv(out / "runs.csv", index=False)
        runs.to_json(out / "runs.json", orient="records", indent=1)
        group_keys = list(cfg.sweep) + (["circuit"] if "circuit" in runs.columns else [])
        summary = summarize(runs, group_keys)
        summary.to_csv(out / "summary.csv", index=False)
        paired = paired_differences(runs, group_keys)
        paired.to_csv(out / "paired_vs_static.csv", index=False)
        if cfg.save_figures and not runs.empty:
            from scqr.viz.plots import plot_experiment
            plot_experiment(runs[runs["status"] == "ok"], out / "figures" / "summary")
        (out / "README.txt").write_text(_readme(cfg, out, total), encoding="utf-8")
        return out


KEY_METRICS = ("makespan", "throughput", "mean_turnaround", "mean_admission_wait", "rt_makespan",
               "rt_reroutes", "rt_aborted_operations", "rt_total_admission_wait", "peak_utilization", "average_utilization", "congestion_events", "rerouted_operations",
               "reroute_rate", "reconsidered_operations", "deferred_operations", "total_defer_time",
               "max_queue_length", "total_latency", "routing_overhead_hops", "capacity_violations",
               "moved_qubits", "mean_route_fidelity", "time_rerouting_s", "time_congestion_analysis_s",
               "netsim_simulated_makespan", "netsim_mean_epr_fidelity")


def summarize(runs: pd.DataFrame, sweep_keys: list[str]) -> pd.DataFrame:
    """Mean, std and 95% confidence half-width (normal approximation) per sweep point and method."""
    ok = runs[runs["status"] == "ok"] if "status" in runs.columns else runs
    if ok.empty:
        return pd.DataFrame()
    group = ["point", *sweep_keys, "method"]
    metrics = [m for m in KEY_METRICS if m in ok.columns]
    rows = []
    for key, g in ok.groupby(group, sort=True, dropna=False):
        row = dict(zip(group, key if isinstance(key, tuple) else (key,)))
        row["n"] = len(g)
        for m in metrics:
            vals = pd.to_numeric(g[m], errors="coerce").dropna()
            if vals.empty:
                continue
            row[f"{m}_mean"] = vals.mean()
            row[f"{m}_std"] = vals.std(ddof=1) if len(vals) > 1 else 0.0
            row[f"{m}_ci95"] = 1.96 * row[f"{m}_std"] / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def paired_differences(runs: pd.DataFrame, sweep_keys: list[str], baseline: str = "static") -> pd.DataFrame:
    """Per-run paired differences (method - baseline) on identical inputs, with win/tie/loss counts."""
    ok = runs[runs["status"] == "ok"] if "status" in runs.columns else runs
    if ok.empty or baseline not in set(ok["method"]):
        return pd.DataFrame()
    metrics = [m for m in ("makespan", "total_defer_time", "deferred_operations", "peak_utilization",
                           "average_utilization", "total_latency") if m in ok.columns]
    index = ["point", "circuit", "run"] if "circuit" in ok.columns else ["point", "run"]
    base = ok[ok["method"] == baseline].set_index(index)
    rows = []
    for method in sorted(set(ok["method"]) - {baseline}):
        other = ok[ok["method"] == method].set_index(index)
        joined = other.join(base, rsuffix="_base", how="inner")
        for key, g in joined.groupby(level=index[:-1]):
            key = key if isinstance(key, tuple) else (key,)
            row = {**dict(zip(index[:-1], key)), "method": method, "baseline": baseline, "n": len(g)}
            for k in sweep_keys:
                if k != "circuit":
                    row[k] = g[k].iloc[0]
            for m in metrics:
                d = pd.to_numeric(g[m], errors="coerce") - pd.to_numeric(g[f"{m}_base"], errors="coerce")
                d = d.dropna()
                row[f"{m}_diff_mean"] = d.mean()
                row[f"{m}_diff_ci95"] = 1.96 * d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else 0.0
                row[f"{m}_lower"] = int((d < -1e-9).sum())
                row[f"{m}_equal"] = int((d.abs() <= 1e-9).sum())
                row[f"{m}_higher"] = int((d > 1e-9).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def _readme(cfg: ExperimentConfig, out: Path, total: int) -> str:
    return (f"SCQR experiment '{cfg.name}'\n"
            f"master_seed={cfg.master_seed} runs={cfg.runs} sweep points={len(cfg.points())} "
            f"(total {total} runs x {len(cfg.methods)} methods)\n"
            f"mode={cfg.mode} workload={cfg.workload}\n\n"
            "Files:\n"
            "  experiment.yaml       resolved experiment + base configuration\n"
            "  seeds.json            master seed and every derived run seed\n"
            "  runs.csv / runs.json  one row per (sweep point, run, method) with all scalar metrics\n"
            "  summary.csv           mean / std / 95% CI per sweep point and method\n"
            "  paired_vs_static.csv  paired per-run differences vs static routing (lower/equal/higher counts)\n"
            "  traces/               per-run results, schedules, congestion/rerouting events, reservations\n"
            "  experiment_log.jsonl  structured decision log\n")

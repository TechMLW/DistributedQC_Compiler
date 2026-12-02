"""Command-line interface: ``python -m scqr <command> ...`` (or the ``scqr`` console script)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from scqr.config import EXECUTION_MODES, SCQRConfig
from scqr.errors import SCQRError
from scqr.logging_utils import configure_logging

DEFAULT_CONFIG = "configs/default.yaml"


def _load_config(path: str | None) -> SCQRConfig:
    if path:
        return SCQRConfig.from_yaml(path)
    if Path(DEFAULT_CONFIG).exists():
        return SCQRConfig.from_yaml(DEFAULT_CONFIG)
    return SCQRConfig()


def _engine(args):
    from scqr.engine import SCQREngine
    cfg = _load_config(args.config)
    overrides = {}
    if getattr(args, "seed", None) is not None:
        overrides["simulation.seed"] = args.seed
    if getattr(args, "mode", None):
        overrides["simulation.mode"] = args.mode
    for item in getattr(args, "set", None) or []:
        key, _, raw = item.partition("=")
        try:
            overrides[key] = json.loads(raw)
        except json.JSONDecodeError:
            overrides[key] = raw
    if overrides:
        cfg = cfg.with_overrides(overrides)
    return SCQREngine(cfg)


def _output_dir(args, label: str) -> Path | None:
    if args.output:
        return Path(args.output)
    if getattr(args, "save", False):
        return Path("results") / "runs" / f"{label}_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    return None


def _emit(result, args, label: str) -> None:
    print(result.summary())
    if args.explain:
        print()
        print(result.explain())
    out = _output_dir(args, label)
    if out is not None:
        files = result.save(out, prefix=result.policy)
        (out / "seed.json").write_text(json.dumps({"master_seed": result.seed, "streams": result.seed_streams},
                                                  indent=2))
        if args.figures:
            from scqr.viz.plots import plot_result_figures
            plot_result_figures(result, out / "figures" / result.policy)
        print(f"\nresults written to {out} ({len(files)} files)")


def cmd_run(args) -> int:
    from scqr.experiments.workloads import load_circuit_file
    engine = _engine(args)
    circuit = load_circuit_file(args.circuit)
    if args.policy == "all":
        results = engine.compare(circuit)
        for r in results.values():
            _emit(r, args, Path(args.circuit).stem)
            print()
    else:
        _emit(engine.run(circuit, policy=args.policy), args, Path(args.circuit).stem)
    return 0


def cmd_inspect(args) -> int:
    from scqr.circuit.dag import OperationDAG
    from scqr.experiments.workloads import load_circuit_file
    from scqr.resources.durations import DurationModel
    engine = _engine(args)
    prepared = engine.prepare(load_circuit_file(args.circuit))
    p = prepared.parsed
    dag = OperationDAG(p.operations, DurationModel(engine.config.timing))
    print(f"Circuit: {p.num_qubits} qubits, {p.num_clbits} clbits, {len(p.operations)} operations "
          f"(decomposed instructions: {p.decompositions or 'none'})")
    print(f"DAG: depth {dag.depth}, nominal critical path {dag.nominal_critical_path():g}")
    for op in p.operations[: args.limit]:
        print(f"  #{op.operation_id:<4} layer {op.layer:<3} {op.label:<28} preds {list(op.predecessors)}")
    if len(p.operations) > args.limit:
        print(f"  ... ({len(p.operations) - args.limit} more)")
    cg = prepared.communication_graph
    print(f"Communication graph: {cg.graph.number_of_edges()} interacting pairs, total weight {cg.total_weight:g}")
    for a, b, w in cg.strongly_interacting_pairs(10):
        print(f"  q{a}-q{b}: {w:g}")
    print(f"Partition ({engine.config.partitioning.method}): {prepared.partition}")
    print(f"Cut cost (hop-weighted): {cg.cut_cost(prepared.partition, prepared.topology.hop_distance):g}")
    return 0


def cmd_topology(args) -> int:
    from scqr.hardware.builders import build_topology
    from scqr.hardware.topology import NetworkTopology
    from scqr.seeding import SeedManager
    if args.file:
        topo = NetworkTopology.from_file(args.file)
    else:
        cfg = _load_config(args.config)
        if args.seed is not None:
            cfg = cfg.with_overrides({"simulation.seed": args.seed})
        topo = build_topology(cfg.qpus, cfg.network, SeedManager(cfg.simulation.seed))
    print(topo.describe())
    if args.export:
        import yaml
        Path(args.export).write_text(yaml.safe_dump(topo.to_dict(), sort_keys=False))
        print(f"topology written to {args.export}")
    return 0


def cmd_experiment(args) -> int:
    from scqr.experiments.runner import ExperimentConfig, ExperimentRunner
    cfg = ExperimentConfig.from_yaml(args.config)
    if args.runs is not None:
        cfg.runs = args.runs
    if args.figures:
        cfg.save_figures = True
    if args.no_traces:
        cfg.save_traces = False
    out = ExperimentRunner(cfg).run(args.output)
    print(f"experiment results written to {out}")
    import pandas as pd
    summary = pd.read_csv(out / "summary.csv") if (out / "summary.csv").stat().st_size > 1 else None
    if summary is not None and not summary.empty:
        cols = [c for c in ("point", "method", "n", "makespan_mean", "deferred_operations_mean",
                            "rerouted_operations_mean", "peak_utilization_mean", "capacity_violations_mean")
                if c in summary.columns]
        print(summary[cols].to_string(index=False))
    return 0


def cmd_demo(args) -> int:
    from scqr.demos import SCENARIOS, narrate
    from scqr.engine import SCQREngine
    sc = SCENARIOS[args.scenario]
    cfg = sc["config"](args.mode)
    engine = SCQREngine(cfg)
    result = engine.run(sc["circuit"](), policy=args.policy)
    print(narrate(result))
    out = _output_dir(args, f"demo_{args.scenario}")
    if out is not None:
        result.save(out, prefix=result.policy)
        if args.figures:
            from scqr.viz.plots import plot_result_figures
            plot_result_figures(result, out / "figures")
        print(f"\nresults written to {out}")
    return 0


def cmd_workloads(args) -> int:
    from scqr.experiments.workloads import available_workloads
    print("\n".join(available_workloads()))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="scqr", description="Selective Congestion-Triggered Qubit Rerouting (SCQR) "
                                "research framework")
    p.add_argument("--log-level", default=None, choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                   help="console log level (default: output.log_level from the config, else WARNING)")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp, circuit=True):
        if circuit:
            sp.add_argument("--circuit", required=True, help="circuit file: .py (build_circuit() or `circuit`) "
                                                             "or .qasm")
        sp.add_argument("--config", help=f"SCQR YAML configuration (default: {DEFAULT_CONFIG} if present)")
        sp.add_argument("--seed", type=int, help="override simulation.seed")
        sp.add_argument("--set", action="append", metavar="PATH=VALUE",
                        help="override any config value, e.g. --set scqr.repartitioning=true (repeatable)")

    r = sub.add_parser("run", help="run the SCQR pipeline on a circuit")
    common(r)
    r.add_argument("--policy", default=None, choices=["static", "global", "scqr", "all"],
                   help="routing policy (default: from config); 'all' compares the three on identical inputs")
    r.add_argument("--mode", choices=EXECUTION_MODES, help="execution mode (default: from config)")
    r.add_argument("--explain", action="store_true", help="print every congestion / rerouting explanation")
    r.add_argument("--output", help="directory for JSON/CSV results")
    r.add_argument("--save", action="store_true", help="save results under results/runs/<circuit>_<time>")
    r.add_argument("--figures", action="store_true", help="also write figures (with --output/--save)")
    r.set_defaults(func=cmd_run)

    i = sub.add_parser("inspect", help="show parsed operations, DAG, communication graph and partition")
    common(i)
    i.add_argument("--limit", type=int, default=40, help="max operations to list")
    i.set_defaults(func=cmd_inspect)

    t = sub.add_parser("topology", help="describe (and optionally export) a topology")
    t.add_argument("--config", help="SCQR configuration whose qpus/network sections define the topology")
    t.add_argument("--file", help="topology YAML/JSON file")
    t.add_argument("--seed", type=int, help="override simulation.seed (random topologies)")
    t.add_argument("--export", help="write the resolved topology to this YAML file")
    t.set_defaults(func=cmd_topology)

    e = sub.add_parser("experiment", help="run a reproducible experiment (creates one result directory)")
    e.add_argument("--config", required=True, help="experiment YAML")
    e.add_argument("--runs", type=int, help="override experiment.runs")
    e.add_argument("--output", help="explicit result directory (default: <results_dir>/<name>_<timestamp>)")
    e.add_argument("--figures", action="store_true", help="save figures")
    e.add_argument("--no-traces", action="store_true", help="skip per-run trace files")
    e.set_defaults(func=cmd_experiment)

    d = sub.add_parser("demo", help="deterministic demonstration scenarios")
    d.add_argument("scenario", choices=["congestion", "deferral"])
    d.add_argument("--policy", default="scqr", choices=["static", "global", "scqr"])
    d.add_argument("--mode", default="full", choices=EXECUTION_MODES)
    d.add_argument("--output", help="directory for results")
    d.add_argument("--save", action="store_true", help="save results under results/runs/")
    d.add_argument("--figures", action="store_true", help="also write figures")
    d.set_defaults(func=cmd_demo)

    w = sub.add_parser("workloads", help="list registered benchmark workloads")
    w.set_defaults(func=cmd_workloads)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    level = args.log_level
    if level is None:
        cfg_path = getattr(args, "config", None)
        level = "WARNING"
        if args.command not in ("experiment",) and (cfg_path or Path(DEFAULT_CONFIG).exists()):
            try:
                level = _load_config(cfg_path).output.log_level
            except SCQRError:
                pass
    configure_logging(level)
    try:
        return args.func(args)
    except SCQRError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

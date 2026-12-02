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
from scqr.paths import resolve

DEFAULT_CONFIG = "configs/default.yaml"


def _load_config(path: str | None) -> SCQRConfig:
    if path:
        return SCQRConfig.from_yaml(path)
    if resolve(DEFAULT_CONFIG) is not None:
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
    for note in result.notes:
        print(f"  NOTE: {note}")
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
    from scqr.experiments.workloads import load_circuits
    engine = _engine(args)
    circuits = load_circuits(args.circuit, recursive=args.recursive)
    if args.together:
        return _run_together(engine, circuits, args)
    if len(circuits) == 1:
        c = circuits[0]
        if args.policy == "all":
            for r in engine.compare(c.workload).values():
                _emit(r, args, c.name)
                print()
        else:
            _emit(engine.run(c.workload, policy=args.policy), args, c.name)
        return 0
    # several circuits: each runs on its own (fresh) system with the same configuration
    policies = ["static", "global", "scqr"] if args.policy == "all" else None
    batch = engine.run_many(circuits, policy=None if args.policy == "all" else args.policy, policies=policies)
    print(batch.summary())
    if args.explain:
        for e in batch.succeeded:
            for r in e.results.values():
                print(f"\n=== {e.name} ({r.policy})")
                print(r.explain())
    out = _output_dir(args, "batch")
    if out is not None:
        batch.save(out)
        if args.figures:
            from scqr.viz.plots import plot_result_figures
            for e in batch.succeeded:
                for pol, r in e.results.items():
                    plot_result_figures(r, out / "figures" / e.name.replace(":", "_") / pol)
        print(f"\nresults written to {out}")
    return 0 if not batch.failed else 1


def _run_together(engine, circuits, args) -> int:
    """All circuits as concurrent jobs on one shared distributed system."""
    gap = args.arrival_gap
    arrivals = [i * gap for i in range(len(circuits))]
    policies = ["static", "global", "scqr"] if args.policy == "all" else None
    res = engine.run_together(circuits, arrivals=arrivals, policy=None if policies else args.policy,
                              policies=policies)
    results = res if isinstance(res, dict) else {res.policy: res}
    for r in results.values():
        print(r.summary())
        print("  jobs:")
        for j in r.jobs:
            print(f"    {j['name']:<28} arrival {j['arrival']:>8.4g}  admitted {j['admission']:>8.4g}  "
                  f"end {j['end']:>8.4g}  turnaround {j['turnaround']:>8.4g}  remote {j['remote_operations']}")
        for n in r.notes:
            print(f"  NOTE: {n}")
        print()
    out = _output_dir(args, "together")
    if out is not None:
        for pol, r in results.items():
            r.save(out, prefix=pol)
        print(f"results written to {out}")
    return 0


def cmd_inspect(args) -> int:
    from scqr.experiments.workloads import load_circuits
    engine = _engine(args)
    circuits = load_circuits(args.circuit, recursive=getattr(args, "recursive", False))
    for i, c in enumerate(circuits):
        if len(circuits) > 1:
            print(("\n" if i else "") + f"===== {c.name}")
        _inspect_one(engine, c.workload, args)
    return 0


def _inspect_one(engine, workload, args) -> None:
    from scqr.circuit.dag import OperationDAG
    from scqr.resources.durations import DurationModel
    prepared = engine.prepare(workload)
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
        cols = [c for c in ("point", "circuit", "method", "n", "makespan_mean", "rt_makespan_mean", "throughput_mean",
                            "mean_turnaround_mean", "deferred_operations_mean", "rerouted_operations_mean",
                            "rt_reroutes_mean", "peak_utilization_mean", "capacity_violations_mean")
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


def cmd_generate(args) -> int:
    """Generate circuits from a registered workload and save them as OpenQASM files."""
    import inspect as _inspect
    from scqr.experiments.workloads import _REGISTRY, available_workloads
    if args.workload not in _REGISTRY:
        print(f"error: unknown workload {args.workload!r}; available: {', '.join(available_workloads())}",
              file=sys.stderr)
        return 2
    sig = _inspect.signature(_REGISTRY[args.workload])
    params = {}
    for item in args.param or []:
        key, _, raw = item.partition("=")
        if key not in sig.parameters or key == "rng":
            allowed = [p for p in sig.parameters if p != "rng"]
            print(f"error: workload {args.workload!r} has no parameter {key!r}; allowed: {allowed}", file=sys.stderr)
            return 2
        try:
            params[key] = json.loads(raw)
        except json.JSONDecodeError:
            params[key] = raw
    return _generate_and_save(args.workload, params, args.count, args.seed, Path(args.out),
                              args.name or args.workload, args.overwrite)


def _generate_and_save(workload: str, params: dict, count: int, seed: int, out: Path, prefix: str,
                       overwrite: bool) -> int:
    from qiskit import qasm2, qasm3
    from qiskit.circuit import ControlFlowOp
    from scqr.experiments.workloads import build_workload, loads_qasm
    from scqr.seeding import SeedManager
    out.mkdir(parents=True, exist_ok=True)
    master = SeedManager(seed)
    for i in range(count):
        rng = master.child(f"generate{i}").generator("workload")
        qc = build_workload(workload, rng, **params)
        dynamic = any(isinstance(ci.operation, ControlFlowOp) for ci in qc.data)
        name = f"{prefix}_{i:02d}" if count > 1 else prefix
        # OpenQASM when it reads back correctly; otherwise QPY (lossless), e.g. conditions OpenQASM 3
        # importers cannot parse yet
        text = qasm3.dumps(qc) if dynamic else qasm2.dumps(qc)
        try:
            loads_qasm(text)
            suffix = ".qasm"
        except Exception:
            suffix = ".qpy"
        path = out / f"{name}{suffix}"
        if path.exists() and not overwrite:
            print(f"error: {path} exists (use --overwrite)", file=sys.stderr)
            return 2
        if suffix == ".qasm":
            path.write_text(text, encoding="utf-8")
        else:
            from qiskit import qpy
            with path.open("wb") as fh:
                qpy.dump(qc, fh)
        n2 = sum(ci.operation.num_qubits == 2 for ci in qc.data)
        print(f"wrote {path}  ({qc.num_qubits} qubits, {len(qc.data)} instructions, {n2} two-qubit gates"
              f"{', dynamic' if dynamic else ''})")
    print(f"\nrun them with:  python -m scqr run --circuit {out} --policy all")
    return 0


def cmd_generate_custom(args) -> int:
    """Generate circuits with chosen properties (interaction pattern, size, concurrency, gate mix, dynamics)."""
    params = {"num_qubits": args.qubits, "two_qubit_gates": args.two_qubit_gates,
              "single_qubit_density": args.single_qubit_density, "pattern": args.pattern,
              "clusters": args.clusters, "cross_fraction": args.cross_fraction, "hubs": args.hubs,
              "parallel": not args.sequential, "gates": args.gates,
              "conditional_fraction": args.conditional_fraction, "measure": not args.no_measure}
    prefix = args.name or f"{args.pattern}_{args.qubits}q_{args.two_qubit_gates}g"
    return _generate_and_save("custom", params, args.count, args.seed, Path(args.out), prefix, args.overwrite)


def cmd_serve(args) -> int:
    from scqr.web.server import serve
    configure_logging("ERROR")
    serve(args.host, args.port, open_browser=args.open)
    return 0


def cmd_workloads(args) -> int:
    import inspect as _inspect
    from scqr.experiments.workloads import _REGISTRY, available_workloads
    for name in available_workloads():
        ps = [f"{p.name}={p.default}" for p in _inspect.signature(_REGISTRY[name]).parameters.values()
              if p.name != "rng" and p.default is not _inspect.Parameter.empty]
        print(f"{name:<24} {' '.join(ps)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="scqr", description="Selective Congestion-Triggered Qubit Rerouting (SCQR) "
                                "research framework")
    p.add_argument("--log-level", default=None, choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                   help="console log level (default: output.log_level from the config, else WARNING)")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp, circuit=True):
        if circuit:
            sp.add_argument("--circuit", required=True, nargs="+", metavar="PATH",
                            help="one or more circuit files (.py defining build_circuit(s)() / circuit(s), "
                                 ".qasm or .qpy), directories, or glob patterns")
            sp.add_argument("--recursive", action="store_true", help="search directories recursively")
        sp.add_argument("--config", help=f"SCQR YAML configuration (default: {DEFAULT_CONFIG} if present)")
        sp.add_argument("--seed", type=int, help="override simulation.seed")
        sp.add_argument("--set", action="append", metavar="PATH=VALUE",
                        help="override any config value, e.g. --set scqr.repartitioning=true (repeatable)")

    r = sub.add_parser("run", help="run the SCQR pipeline on one or more circuits")
    common(r)
    r.add_argument("--policy", default=None, choices=["static", "global", "scqr", "all"],
                   help="routing policy (default: from config); 'all' compares the three on identical inputs")
    r.add_argument("--mode", choices=EXECUTION_MODES, help="execution mode (default: from config)")
    r.add_argument("--explain", action="store_true", help="print every congestion / rerouting explanation")
    r.add_argument("--output", help="directory for JSON/CSV results")
    r.add_argument("--save", action="store_true", help="save results under results/runs/<circuit>_<time>")
    r.add_argument("--figures", action="store_true", help="also write figures (with --output/--save)")
    r.add_argument("--together", action="store_true",
                   help="run all circuits concurrently as jobs on ONE shared system (instead of one by one)")
    r.add_argument("--arrival-gap", type=float, default=0.0,
                   help="with --together: arrival time spacing between consecutive circuits (default 0)")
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

    g = sub.add_parser("generate", help="generate new circuits from a workload and save them as OpenQASM files")
    g.add_argument("--workload", required=True, help="workload generator (see `scqr workloads`)")
    g.add_argument("--param", action="append", metavar="NAME=VALUE",
                   help="generator parameter, e.g. --param num_qubits=12 (repeatable)")
    g.add_argument("--count", type=int, default=1, help="how many different circuits to generate")
    g.add_argument("--seed", type=int, default=0, help="seed: same seed -> same circuits, new seed -> new circuits")
    g.add_argument("--out", default="my_circuits", help="output folder (default: my_circuits)")
    g.add_argument("--name", help="file name prefix (default: the workload name)")
    g.add_argument("--overwrite", action="store_true", help="replace existing files")
    g.set_defaults(func=cmd_generate)

    gc = sub.add_parser("generate-custom", help="generate circuits with chosen properties (pattern, size, "
                                                 "concurrency, gate mix, mid-circuit feed-forward)")
    gc.add_argument("--qubits", type=int, default=12, help="number of qubits (default 12)")
    gc.add_argument("--two-qubit-gates", type=int, default=40, help="number of two-qubit gates (default 40)")
    gc.add_argument("--single-qubit-density", type=float, default=0.3,
                    help="probability of a rotation on each qubit before each layer (default 0.3)")
    gc.add_argument("--pattern", default="random",
                    choices=["random", "nearest", "all_to_all", "clustered", "hub", "bipartite"],
                    help="which qubit pairs interact (default random)")
    gc.add_argument("--clusters", type=int, default=3, help="clustered: number of groups (default 3)")
    gc.add_argument("--cross-fraction", type=float, default=0.2,
                    help="clustered: probability a gate crosses groups (default 0.2)")
    gc.add_argument("--hubs", type=int, default=1, help="hub: number of hot-spot qubits (default 1)")
    gc.add_argument("--sequential", action="store_true",
                    help="one two-qubit gate per layer (low concurrency) instead of packed parallel layers")
    gc.add_argument("--gates", default="cx", help="two-qubit gate types, e.g. cx,cz,swap,ecr (default cx)")
    gc.add_argument("--conditional-fraction", type=float, default=0.0,
                    help="fraction of gates preceded by a mid-circuit measurement + conditional X (default 0)")
    gc.add_argument("--no-measure", action="store_true", help="omit the final measurement")
    gc.add_argument("--count", type=int, default=1, help="how many different circuits")
    gc.add_argument("--seed", type=int, default=0, help="same seed -> same circuits; new seed -> new circuits")
    gc.add_argument("--out", default="my_circuits", help="output folder (default my_circuits)")
    gc.add_argument("--name", help="file name prefix (default <pattern>_<qubits>q_<gates>g)")
    gc.add_argument("--overwrite", action="store_true", help="replace existing files")
    gc.set_defaults(func=cmd_generate_custom)

    sv = sub.add_parser("serve", help="interactive dashboard in the browser (local web server)")
    sv.add_argument("--host", default="127.0.0.1", help="bind address (default: localhost only)")
    sv.add_argument("--port", type=int, default=8765)
    sv.add_argument("--open", action="store_true", help="open the dashboard in the default browser")
    sv.set_defaults(func=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    level = args.log_level
    if level is None:
        cfg_path = getattr(args, "config", None)
        level = "WARNING"
        if args.command not in ("experiment",) and (cfg_path or resolve(DEFAULT_CONFIG) is not None):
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

"""SCQREngine: the end-to-end pipeline.

::

    QuantumCircuit / operation list
      -> parsing + normalization            (scqr.circuit.parser)
      -> operation DAG                      (scqr.circuit.dag)
      -> logical communication graph        (scqr.circuit.comm_graph)
      -> initial partition                  (scqr.mapping.partition)
      -> logical -> physical mapping        (scqr.mapping.mapping)
      -> candidate routes                   (scqr.routing.routes)
      -> windowed scheduling, demand, reservation, congestion detection,
         selective rerouting, deferral, optional repartitioning
                                            (scqr.scheduling.planner + scqr.algorithm)
      -> final execution plan               (scqr.scheduling.plan)
      -> routed Qiskit circuit + validation (scqr.backends.qiskit_routed, scqr.validation)
      -> discrete-event network simulation  (scqr.backends: SeQUeNCe or NetSquid kernel)
      -> metrics + result                   (scqr.metrics, scqr.result)

Execution modes (``simulation.mode``):

``routing_only``           parse -> partition -> mapping -> initial candidate routes
``routing_plus_schedule``  + scheduling / congestion / SCQR / execution plan
``network_simulation``     + discrete-event replay of the plan (``network_simulation.backend``)
``netsquid``               same, forced onto the NetSquid backend
``qiskit_simulation``      + routed circuit + Qiskit correctness validation
``full``                   + both (network simulation skipped with a note if no simulator is
                           installed, unless ``network_simulation.required``)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from qiskit import QuantumCircuit

from scqr.algorithm.rerouting import make_policy
from scqr.backends.qiskit_routed import RoutedCircuitBuilder
from scqr.circuit.comm_graph import LogicalCommunicationGraph
from scqr.circuit.dag import OperationDAG
from scqr.circuit.parser import CircuitParser, ParsedCircuit
from scqr.config import EXECUTION_MODES, SCQRConfig
from scqr.errors import BackendUnavailableError, ConfigurationError
from scqr.hardware.builders import build_topology
from scqr.hardware.dynamics import DYNAMICS_STREAM, NetworkDynamics
from scqr.hardware.topology import NetworkTopology
from scqr.logging_utils import get_logger
from scqr.mapping.mapping import QubitMapping
from scqr.mapping.partition import PARTITION_STREAM, ExplicitPartitioner, make_partitioner
from scqr.metrics import compute_metrics, compute_stream_metrics
from scqr.resources.durations import DurationModel
from scqr.resources.ledger import ReservationStatus
from scqr.result import BatchEntry, BatchResult, SCQRResult, StreamResult
from scqr.routing.routes import RouteGenerator
from scqr.scheduling.planner import Planner, initial_routes
from scqr.scheduling.stream import JOB_STREAM, Job, StreamPlanner, poisson_jobs
from scqr.seeding import SeedManager
from scqr.timing import StageTimer
from scqr.validation.qiskit_validation import QiskitValidator

LOG = get_logger("engine")

POLICIES: dict[str, dict[str, Any]] = {
    "static": {"scqr.enabled": False},
    "global": {"scqr.enabled": True, "scqr.selective": False},
    "scqr": {"scqr.enabled": True, "scqr.selective": True},
}


@dataclass
class PreparedWorkload:
    """Policy-independent preparation, shared by every method compared on the same run."""

    parsed: ParsedCircuit
    communication_graph: LogicalCommunicationGraph
    topology: NetworkTopology
    partition: dict[int, int]
    route_generator: RouteGenerator
    seeds: SeedManager
    stage_seconds: dict[str, float]
    dynamics: NetworkDynamics | None = None   # time-varying network (same events for every policy)
    notes: list[str] = field(default_factory=list)


class SCQREngine:
    """Entry point: ``SCQREngine.from_config("configs/default.yaml").run(circuit)``."""

    def __init__(self, config: SCQRConfig | None = None, topology: NetworkTopology | None = None) -> None:
        self.config = (config or SCQRConfig()).validate()
        self._topology = topology

    @classmethod
    def from_config(cls, source: str | Path | Mapping[str, Any] | SCQRConfig | None = None,
                    overrides: Mapping[str, Any] | None = None,
                    topology: NetworkTopology | None = None) -> "SCQREngine":
        if source is None:
            cfg = SCQRConfig()
        elif isinstance(source, SCQRConfig):
            cfg = source.copy()
        elif isinstance(source, Mapping):
            cfg = SCQRConfig.from_dict(source)
        else:
            cfg = SCQRConfig.from_yaml(source)
        if overrides:
            cfg = cfg.with_overrides(overrides)
        return cls(cfg, topology)

    # ------------------------------------------------------------ preparation
    def prepare(self, workload: QuantumCircuit | Sequence[Any], topology: NetworkTopology | None = None,
                partition: Mapping[int, int] | None = None) -> PreparedWorkload:
        cfg = self.config
        seeds = SeedManager(cfg.simulation.seed)
        timer = StageTimer()
        with timer.stage("parsing"):
            parsed = CircuitParser(dt=cfg.simulation.dt, seed=seeds.int_seed("transpiler")).parse(workload)
        with timer.stage("communication_graph"):
            comm = LogicalCommunicationGraph(parsed.operations, parsed.num_qubits)
        notes: list[str] = []
        topo = topology or self._topology or self._generated_topology(parsed.num_qubits, seeds, notes)
        topo.validate()
        need = int(cfg.timing.epr_pairs.get("swap", 2))
        if any(op.gate_type == "swap" for op in parsed.operations) and any(
                l.effective_capacity < need for l in topo.links.values()):
            with timer.stage("parsing"):
                parsed = CircuitParser(dt=cfg.simulation.dt, seed=seeds.int_seed("transpiler"),
                                       decompose_swaps=True).parse(workload)
                comm = LogicalCommunicationGraph(parsed.operations, parsed.num_qubits)
            msg = (f"SWAP gates were decomposed into 3 CX each: a remote SWAP needs {need} concurrent EPR pairs "
                   f"and some links have lower capacity")
            LOG.warning(msg)
            notes.append(msg)
        with timer.stage("partitioning"):
            if partition is not None:
                part = ExplicitPartitioner(partition).partition(parsed.num_qubits, comm, topo,
                                                                seeds.generator(PARTITION_STREAM))
            else:
                part = make_partitioner(cfg.partitioning).partition(parsed.num_qubits, comm, topo,
                                                                    seeds.generator(PARTITION_STREAM))
        LOG.info(f"Prepared workload: {len(parsed.operations)} operations on {parsed.num_qubits} qubits; "
                 f"{topo.num_qpus} QPUs; partition {part}")
        dynamics = NetworkDynamics.from_config(topo, cfg.dynamics, seeds.generator(DYNAMICS_STREAM))
        return PreparedWorkload(parsed, comm, topo, part, RouteGenerator(topo, cfg.routing), seeds, timer.as_dict(),
                                None if dynamics.is_static else dynamics, notes)

    def _generated_topology(self, num_qubits: int, seeds: SeedManager, notes: list[str]) -> NetworkTopology:
        """Topology from the configuration; generated topologies grow (``qpus.auto_scale``) to fit the workload."""
        cfg = self.config
        qcfg = cfg.qpus
        fixed = cfg.network.topology in ("file", "explicit")
        if not fixed and qcfg.auto_scale and num_qubits > qcfg.count * qcfg.qubits_per_qpu:
            new_count = -(-num_qubits // qcfg.qubits_per_qpu)
            msg = (f"auto-scaled qpus.count from {qcfg.count} to {new_count} to fit {num_qubits} logical qubits "
                   f"({qcfg.qubits_per_qpu} per QPU); disable with qpus.auto_scale: false")
            LOG.warning(msg)
            notes.append(msg)
            qcfg = copy.deepcopy(qcfg)
            qcfg.count = new_count
        return build_topology(qcfg, cfg.network, seeds)

    # ------------------------------------------------------------------ runs
    def run(self, workload: QuantumCircuit | Sequence[Any] | None = None, *, prepared: PreparedWorkload | None = None,
            policy: str | None = None, mode: str | None = None) -> SCQRResult:
        """Run the full pipeline (or the part selected by ``mode``) for one policy."""
        if policy and policy not in POLICIES:
            raise ConfigurationError(f"unknown policy '{policy}'; choose from {sorted(POLICIES)}")
        if prepared is None:
            if workload is None:
                raise ConfigurationError("run() needs a workload or a prepared workload")
            prepared = self.prepare(workload)
        cfg = self.config.with_overrides(POLICIES[policy]) if policy else self.config
        mode = mode or cfg.simulation.mode
        if mode not in EXECUTION_MODES:
            raise ConfigurationError(f"unknown mode '{mode}'")
        timer = StageTimer()
        for k, v in prepared.stage_seconds.items():
            timer.add(k, v)
        parsed, topo = prepared.parsed, prepared.topology

        operations = copy.deepcopy(parsed.operations)  # per-run copies: status/analysis are run-specific
        with timer.stage("dag"):
            dag = OperationDAG(operations, DurationModel(cfg.timing))
        with timer.stage("mapping"):
            mapping = QubitMapping.from_partition(topo, prepared.partition)
            mapping.validate(parsed.num_qubits)
        with timer.stage("routing"):
            init_routes = initial_routes(dag, mapping, prepared.route_generator)

        result = SCQRResult(
            mode=mode, policy=cfg.scqr.policy_name, seed=cfg.simulation.seed, config=cfg.to_dict(),
            original_circuit=parsed.original, normalized_circuit=parsed.normalized, operations=operations,
            operation_dag=dag, logical_communication_graph=prepared.communication_graph, topology=topo,
            initial_partition=dict(prepared.partition), initial_mapping=mapping.to_dict(),
            routes=dict(init_routes), initial_routes=dict(init_routes))
        result.notes.extend(prepared.notes)
        if mode == "routing_only":
            result.final_mapping = mapping.to_dict()
            result.metrics = {"policy": result.policy, "total_operations": len(operations),
                              "remote_operations": len(init_routes),
                              "two_qubit_operations": sum(o.is_two_qubit for o in operations),
                              **{f"time_{k}_s": v for k, v in timer.as_dict().items()}}
            result.stage_seconds = timer.as_dict()
            result.seed_streams = prepared.seeds.streams_used
            return result

        planned_dynamics = prepared.dynamics.announced() if prepared.dynamics else None
        planner = Planner(cfg, topo, dag, mapping, prepared.route_generator, make_policy(cfg.scqr), timer,
                          dynamics=planned_dynamics)
        outcome = planner.plan()
        plan = outcome.plan
        result.execution_windows = outcome.windows
        result.scheduled_operations = plan.ordered()
        result.routes = {s.operation_id: s.route for s in plan.ordered() if s.route is not None}
        result.resource_reservations = [r.to_dict() for r in outcome.ledger.reservations(
            status=ReservationStatus.COMMITTED)]
        result.congestion_events = outcome.congestion_events
        result.rerouting_events = outcome.reroutes
        result.rerouting_decisions = outcome.decisions
        result.deferred_operations = outcome.deferrals
        result.reconsidered_operations = sorted(outcome.reconsidered)
        result.repartition_events = outcome.repartition_events
        result.final_mapping = plan.final_mapping
        result.final_execution_plan = plan

        validation = None
        if mode in ("qiskit_simulation", "full"):
            routed = RoutedCircuitBuilder(topo, cfg.timing).build(plan, parsed)
            result.routed_circuit = routed.circuit
            with timer.stage("qiskit_validation"):
                report = QiskitValidator(cfg.validation.qiskit_shots, cfg.validation.tvd_tolerance,
                                         cfg.validation.max_qubits, prepared.seeds.int_seed("qiskit"),
                                         cfg.validation.simulator_method, cfg.validation.strategy,
                                         cfg.validation.simulate_max_qubits, cfg.validation.timeout_s
                                         ).validate(parsed.normalized, routed, plan, dag)
            validation = report.to_dict()
            result.quantum_results = {"validation": validation, "routed_qubits": routed.num_qubits,
                                      "routed_epr_pairs": routed.epr_pairs_used, "notes": routed.notes}
            if report.performed and not report.passed:
                LOG.error(f"Qiskit validation FAILED ({report.method}): {report.reason or report.tvd}")

        if mode in ("network_simulation", "netsquid", "full"):
            stats = self._run_network(cfg, topo, plan, dag, prepared.seeds, mode, result, planned_dynamics)
            if stats is not None:
                timer.add("network_simulation", stats.get("runtime_seconds", 0.0))
                result.network_statistics = stats

        if mode == "runtime_simulation":
            from scqr.backends import make_kernel
            from scqr.backends.runtime import RuntimeExecutor
            rt_policy = cfg.runtime.policy or cfg.scqr.policy_name
            with timer.stage("runtime_simulation"):
                executor = RuntimeExecutor(make_kernel(cfg.network_simulation.backend), topo, cfg,
                                           prepared.route_generator, prepared.dynamics, rt_policy)
                result.runtime_statistics = executor.run(plan, dag, prepared.seeds.int_seed("runtime"))
            if result.runtime_statistics["operations_unfinished"]:
                result.notes.append(f"runtime simulation could not complete operations "
                                    f"{result.runtime_statistics['operations_unfinished'][:10]}")

        result.stage_seconds = timer.as_dict()
        result.seed_streams = prepared.seeds.streams_used
        result.metrics = compute_metrics(outcome, dag, topo, cfg, result.network_statistics, validation,
                                         result.stage_seconds, result.runtime_statistics)
        return result

    def compare(self, workload: QuantumCircuit | Sequence[Any], policies: Sequence[str] = ("static", "global", "scqr"),
                mode: str | None = None, topology: NetworkTopology | None = None,
                partition: Mapping[int, int] | None = None) -> dict[str, SCQRResult]:
        """Run several policies on the *same* circuit, topology, initial mapping, seed and resources."""
        prepared = self.prepare(workload, topology=topology, partition=partition)
        return {p: self.run(prepared=prepared, policy=p, mode=mode) for p in policies}

    # -------------------------------------------------------------- streams
    def prepare_stream(self, topology: NetworkTopology | None = None, max_job_qubits: int = 0) -> PreparedWorkload:
        """Policy-independent setup for streaming runs (topology, dynamics, route cache)."""
        cfg = self.config
        seeds = SeedManager(cfg.simulation.seed)
        notes: list[str] = []
        topo = topology or self._topology or self._generated_topology(max_job_qubits, seeds, notes)
        topo.validate()
        dynamics = NetworkDynamics.from_config(topo, cfg.dynamics, seeds.generator(DYNAMICS_STREAM))
        return PreparedWorkload(None, None, topo, {}, RouteGenerator(topo, cfg.routing), seeds, {},  # type: ignore[arg-type]
                                None if dynamics.is_static else dynamics, notes)

    def generate_jobs(self, num_jobs: int, arrival_rate: float, workload: str, params: Mapping[str, Any] | None = None
                      ) -> list[Job]:
        """Seeded Poisson job stream (stream ``jobs`` of the master seed)."""
        return poisson_jobs(num_jobs, arrival_rate, workload, dict(params or {}),
                            SeedManager(self.config.simulation.seed).generator(JOB_STREAM))

    def run_stream(self, jobs: Sequence[Job | tuple[float, Any]], *, policy: str | None = None,
                   mode: str | None = None, prepared: PreparedWorkload | None = None) -> StreamResult:
        """Plan (and optionally simulate / validate) a stream of jobs arriving over time."""
        if policy and policy not in POLICIES:
            raise ConfigurationError(f"unknown policy '{policy}'; choose from {sorted(POLICIES)}")
        cfg = self.config.with_overrides(POLICIES[policy]) if policy else self.config
        mode = mode or cfg.simulation.mode
        if mode in ("routing_only", "runtime_simulation"):
            raise ConfigurationError(f"mode '{mode}' is not available for streams")
        job_list = [j if isinstance(j, Job) else Job(i, float(j[0]), j[1], *(j[2:3])) for i, j in enumerate(jobs)]
        prepared = prepared or self.prepare_stream(max_job_qubits=_max_qubits(job_list))
        timer = StageTimer()
        planned_dynamics = prepared.dynamics.announced() if prepared.dynamics else None
        outcome = StreamPlanner(cfg, prepared.topology, prepared.route_generator, prepared.seeds,
                                planned_dynamics, timer).run(job_list)
        result = StreamResult(
            policy=outcome.combined_plan.policy, mode=mode, seed=cfg.simulation.seed, config=cfg.to_dict(),
            topology=prepared.topology, jobs=[j.summary() for j in outcome.jobs],
            scheduled_operations=outcome.combined_plan.ordered(),
            congestion_events=[{"job_id": j.job_id, **e.to_dict()} for j in outcome.jobs
                               for e in j.outcome.congestion_events],
            rerouting_events=[{"job_id": j.job_id, **d.to_dict()} for j in outcome.jobs for d in j.outcome.reroutes],
            deferred_operations=[{"job_id": j.job_id, **d.to_dict()} for j in outcome.jobs
                                 for d in j.outcome.deferrals],
            dynamics_events=prepared.dynamics.to_list() if prepared.dynamics else [], notes=list(prepared.notes))
        if mode in ("qiskit_simulation", "full"):
            builder = RoutedCircuitBuilder(prepared.topology, cfg.timing)
            for j in outcome.jobs:
                routed = builder.build(j.outcome.plan, j.parsed)
                routed.final_mapping = {l - j.logical_offset: v for l, v in routed.final_mapping.items()}
                with timer.stage("qiskit_validation"):
                    rep = QiskitValidator(cfg.validation.qiskit_shots, cfg.validation.tvd_tolerance,
                                          cfg.validation.max_qubits, prepared.seeds.int_seed(f"qiskit:job{j.job_id}"),
                                          cfg.validation.simulator_method, cfg.validation.strategy,
                                          cfg.validation.simulate_max_qubits, cfg.validation.timeout_s
                                          ).validate(j.parsed.normalized, routed, j.outcome.plan, j.dag)
                result.validations[j.job_id] = rep.to_dict()
        if mode in ("network_simulation", "netsquid", "full"):
            from scqr.backends import resolve_network_backend, run_network_simulation
            backend = "netsquid" if mode == "netsquid" else cfg.network_simulation.backend
            try:
                resolve_network_backend(backend)
            except BackendUnavailableError as exc:
                if mode != "full" or cfg.network_simulation.required:
                    raise
                result.notes.append(f"network simulation skipped: {exc}")
            else:
                net_cfg = copy.deepcopy(cfg.network_simulation)
                net_cfg.backend = backend
                result.network_statistics = run_network_simulation(
                    outcome.combined_plan, outcome.replay_dag(), prepared.topology, cfg.timing, net_cfg,
                    prepared.seeds.int_seed("network_simulation"), dynamics=planned_dynamics)
        result.metrics = compute_stream_metrics(outcome, prepared.topology, cfg, result.network_statistics)
        if result.validations:
            result.metrics["validation_passed"] = all(v["passed"] for v in result.validations.values()
                                                      if v["performed"])
        for k, v in timer.as_dict().items():
            result.metrics[f"time_{k}_s"] = v
        return result

    def compare_stream(self, jobs: Sequence[Job | tuple[float, Any]],
                       policies: Sequence[str] = ("static", "global", "scqr"), mode: str | None = None
                       ) -> dict[str, StreamResult]:
        """Every policy receives the same jobs, topology, network dynamics and seed."""
        job_list = [j if isinstance(j, Job) else Job(i, float(j[0]), j[1], *(j[2:3])) for i, j in enumerate(jobs)]
        prepared = self.prepare_stream(max_job_qubits=_max_qubits(job_list))
        return {p: self.run_stream(job_list, policy=p, mode=mode, prepared=prepared) for p in policies}

    # ------------------------------------------------------- many circuits
    def run_many(self, circuits: Sequence[Any], *, policy: str | None = None, mode: str | None = None,
                 policies: Sequence[str] | None = None, stop_on_error: bool = False) -> BatchResult:
        """Run several circuits independently (each on its own fresh system, same configuration and seed).

        ``circuits`` may contain ``QuantumCircuit`` objects, operation lists, ``NamedCircuit`` objects or
        ``(name, circuit)`` pairs. With ``policies`` every circuit is compared across those policies on
        identical inputs. A failing circuit is recorded with its error and does not stop the batch
        (unless ``stop_on_error``).
        """
        pols = list(policies) if policies else [policy or self.config.scqr.policy_name]
        entries: list[BatchEntry] = []
        for name, wl in _named(circuits):
            try:
                if len(pols) == 1 and not policies:
                    res = {pols[0]: self.run(wl, policy=policy, mode=mode)}
                else:
                    res = self.compare(wl, policies=pols, mode=mode)
                entries.append(BatchEntry(name, res, None))
            except Exception as exc:  # recorded per circuit, never silently dropped
                if stop_on_error:
                    raise
                LOG.error(f"circuit {name!r} failed: {type(exc).__name__}: {exc}")
                entries.append(BatchEntry(name, None, f"{type(exc).__name__}: {exc}"))
        return BatchResult(entries, pols, mode or self.config.simulation.mode)

    def compare_many(self, circuits: Sequence[Any], policies: Sequence[str] = ("static", "global", "scqr"),
                     mode: str | None = None) -> BatchResult:
        return self.run_many(circuits, policies=policies, mode=mode)

    def run_together(self, circuits: Sequence[Any], *, arrivals: Sequence[float] | None = None,
                     policy: str | None = None, policies: Sequence[str] | None = None,
                     mode: str | None = None) -> StreamResult | dict[str, StreamResult]:
        """Execute several circuits **concurrently on one shared distributed system**.

        Each circuit is a job; ``arrivals`` gives its arrival time (default: all at t=0). Jobs are
        admitted when enough qubits are free and share every link and communication qubit.
        Returns one :class:`StreamResult`, or ``{policy: StreamResult}`` when ``policies`` is given.
        """
        named = list(_named(circuits))
        if arrivals is not None and len(arrivals) != len(named):
            raise ConfigurationError("arrivals must give one time per circuit")
        jobs = [Job(i, float(arrivals[i]) if arrivals is not None else 0.0, wl, name)
                for i, (name, wl) in enumerate(named)]
        if policies:
            return self.compare_stream(jobs, policies=policies, mode=mode)
        return self.run_stream(jobs, policy=policy, mode=mode)

    # ------------------------------------------------------------- backends
    @staticmethod
    def _run_network(cfg: SCQRConfig, topo, plan, dag, seeds: SeedManager, mode: str, result: SCQRResult,
                     dynamics: NetworkDynamics | None = None):
        from scqr.backends import resolve_network_backend, run_network_simulation

        backend = "netsquid" if mode == "netsquid" else cfg.network_simulation.backend
        try:
            resolve_network_backend(backend)
        except BackendUnavailableError as exc:
            if mode != "full" or cfg.network_simulation.required:
                raise
            LOG.warning(f"network simulation skipped: {exc}")
            result.notes.append(f"network simulation skipped: {exc}")
            return None
        net_cfg = copy.deepcopy(cfg.network_simulation)
        net_cfg.backend = backend
        stats = run_network_simulation(plan, dag, topo, cfg.timing, net_cfg, seeds.int_seed("network_simulation"),
                                       dynamics=dynamics)
        if stats["occupancy_violations"] or stats["operations_unfinished"]:
            LOG.error(f"network simulation reported problems: {stats['occupancy_violations'][:3]} "
                      f"unfinished={stats['operations_unfinished'][:5]}")
        return stats


def _named(circuits: Sequence[Any]):
    """Yield ``(name, workload)`` for circuits given in any supported form."""
    from scqr.experiments.workloads import NamedCircuit
    for i, c in enumerate(circuits):
        if isinstance(c, NamedCircuit):
            yield c.name, c.workload
        elif isinstance(c, tuple) and len(c) == 2 and isinstance(c[0], str):
            yield c
        else:
            yield (getattr(c, "name", None) or f"circuit{i}"), c


def _max_qubits(jobs: Sequence[Job]) -> int:
    best = 0
    for j in jobs:
        w = j.workload
        if isinstance(w, QuantumCircuit):
            best = max(best, w.num_qubits)
        else:
            best = max(best, CircuitParser().parse(w).num_qubits)
    return best

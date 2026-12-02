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
from dataclasses import dataclass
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
from scqr.hardware.topology import NetworkTopology
from scqr.logging_utils import get_logger
from scqr.mapping.mapping import QubitMapping
from scqr.mapping.partition import PARTITION_STREAM, ExplicitPartitioner, make_partitioner
from scqr.metrics import compute_metrics
from scqr.resources.durations import DurationModel
from scqr.resources.ledger import ReservationStatus
from scqr.result import SCQRResult
from scqr.routing.routes import RouteGenerator
from scqr.scheduling.planner import Planner, initial_routes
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
        topo = topology or self._topology or build_topology(cfg.qpus, cfg.network, seeds)
        topo.validate()
        with timer.stage("partitioning"):
            if partition is not None:
                part = ExplicitPartitioner(partition).partition(parsed.num_qubits, comm, topo,
                                                                seeds.generator(PARTITION_STREAM))
            else:
                part = make_partitioner(cfg.partitioning).partition(parsed.num_qubits, comm, topo,
                                                                    seeds.generator(PARTITION_STREAM))
        LOG.info(f"Prepared workload: {len(parsed.operations)} operations on {parsed.num_qubits} qubits; "
                 f"{topo.num_qpus} QPUs; partition {part}")
        return PreparedWorkload(parsed, comm, topo, part, RouteGenerator(topo, cfg.routing), seeds, timer.as_dict())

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
        if mode == "routing_only":
            result.final_mapping = mapping.to_dict()
            result.metrics = {"policy": result.policy, "total_operations": len(operations),
                              "remote_operations": len(init_routes),
                              "two_qubit_operations": sum(o.is_two_qubit for o in operations),
                              **{f"time_{k}_s": v for k, v in timer.as_dict().items()}}
            result.stage_seconds = timer.as_dict()
            result.seed_streams = prepared.seeds.streams_used
            return result

        planner = Planner(cfg, topo, dag, mapping, prepared.route_generator, make_policy(cfg.scqr), timer)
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
                                         cfg.validation.simulator_method).validate(parsed.normalized, routed)
            validation = report.to_dict()
            result.quantum_results = {"validation": validation, "routed_qubits": routed.num_qubits,
                                      "routed_epr_pairs": routed.epr_pairs_used, "notes": routed.notes}
            if report.performed and not report.passed:
                LOG.error(f"Qiskit validation FAILED: TVD {report.tvd:.4f} > {report.threshold:.4f}")

        if mode in ("network_simulation", "netsquid", "full"):
            stats = self._run_network(cfg, topo, plan, dag, prepared.seeds, mode, result)
            if stats is not None:
                timer.add("network_simulation", stats.get("runtime_seconds", 0.0))
                result.network_statistics = stats

        result.stage_seconds = timer.as_dict()
        result.seed_streams = prepared.seeds.streams_used
        result.metrics = compute_metrics(outcome, dag, topo, cfg, result.network_statistics, validation,
                                         result.stage_seconds)
        return result

    def compare(self, workload: QuantumCircuit | Sequence[Any], policies: Sequence[str] = ("static", "global", "scqr"),
                mode: str | None = None, topology: NetworkTopology | None = None,
                partition: Mapping[int, int] | None = None) -> dict[str, SCQRResult]:
        """Run several policies on the *same* circuit, topology, initial mapping, seed and resources."""
        prepared = self.prepare(workload, topology=topology, partition=partition)
        return {p: self.run(prepared=prepared, policy=p, mode=mode) for p in policies}

    # ------------------------------------------------------------- backends
    @staticmethod
    def _run_network(cfg: SCQRConfig, topo, plan, dag, seeds: SeedManager, mode: str, result: SCQRResult):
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
        stats = run_network_simulation(plan, dag, topo, cfg.timing, net_cfg, seeds.int_seed("network_simulation"))
        if stats["occupancy_violations"] or stats["operations_unfinished"]:
            LOG.error(f"network simulation reported problems: {stats['occupancy_violations'][:3]} "
                      f"unfinished={stats['operations_unfinished'][:5]}")
        return stats

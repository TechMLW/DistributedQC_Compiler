"""Structured SCQR result object and serialization."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from qiskit import QuantumCircuit, qasm3

from scqr.algorithm.congestion import CongestionEvent
from scqr.algorithm.repartitioning import RepartitionEvent
from scqr.algorithm.rerouting import RerouteDecision
from scqr.circuit.comm_graph import LogicalCommunicationGraph
from scqr.circuit.dag import OperationDAG
from scqr.circuit.operations import Operation
from scqr.hardware.topology import NetworkTopology
from scqr.routing.routes import Route
from scqr.scheduling.plan import ExecutionPlan, ScheduledOperation
from scqr.scheduling.planner import DeferralRecord, WindowSummary


@dataclass
class SCQRResult:
    """Everything one SCQR run produced. Fields not computed in the chosen mode are ``None``/empty."""

    mode: str
    policy: str
    seed: int
    config: dict[str, Any]
    original_circuit: QuantumCircuit
    normalized_circuit: QuantumCircuit
    operations: list[Operation]
    operation_dag: OperationDAG
    logical_communication_graph: LogicalCommunicationGraph
    topology: NetworkTopology
    initial_partition: dict[int, int]
    initial_mapping: dict[str, Any]
    routes: dict[int, Route] = field(default_factory=dict)            # reserved (or, routing_only, initial) routes
    initial_routes: dict[int, Route] = field(default_factory=dict)
    execution_windows: list[WindowSummary] = field(default_factory=list)
    scheduled_operations: list[ScheduledOperation] = field(default_factory=list)
    resource_reservations: list[dict[str, Any]] = field(default_factory=list)
    congestion_events: list[CongestionEvent] = field(default_factory=list)
    rerouting_events: list[RerouteDecision] = field(default_factory=list)   # applied reroutes
    rerouting_decisions: list[RerouteDecision] = field(default_factory=list)  # applied + rejected
    deferred_operations: list[DeferralRecord] = field(default_factory=list)
    reconsidered_operations: list[int] = field(default_factory=list)  # ops whose routes were re-evaluated
    repartition_events: list[RepartitionEvent] = field(default_factory=list)
    final_mapping: dict[str, Any] = field(default_factory=dict)
    final_execution_plan: ExecutionPlan | None = None
    routed_circuit: QuantumCircuit | None = None
    network_statistics: dict[str, Any] | None = None   # discrete-event simulation (SeQUeNCe/NetSquid)
    quantum_results: dict[str, Any] | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    stage_seconds: dict[str, float] = field(default_factory=dict)
    seed_streams: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    # ------------------------------------------------------------ views
    def explain(self, limit: int | None = None) -> str:
        """Human-readable explanation of every congestion and rerouting decision."""
        parts = [f"SCQR run: policy={self.policy} mode={self.mode} seed={self.seed}"]
        for e in self.congestion_events[:limit]:
            parts.append(e.explain())
        for d in self.rerouting_events[:limit]:
            parts.append("-" * 60 + "\n" + d.explain())
        for d in self.deferred_operations[:limit]:
            if d.defer_duration > 0:
                parts.append(f"Operation {d.operation_id} ({d.label}) deferred from t={d.ready:g} to t={d.start:g} "
                             f"({d.retries} placement attempts): {d.blocking}")
        for r in self.repartition_events[:limit]:
            parts.append(f"Repartition check after window {r.window} on region {r.region}: {r.reason}")
        return "\n".join(parts)

    def summary(self) -> str:
        m = self.metrics
        keys = ("total_operations", "two_qubit_operations", "remote_operations", "congestion_events",
                "rerouted_operations", "reconsidered_operations", "deferred_operations", "peak_utilization",
                "average_utilization", "makespan", "capacity_violations", "moved_qubits",
                "validation_passed", "netsim_backend", "netsim_simulated_makespan",
                "netsim_mean_epr_fidelity")
        lines = [f"policy={self.policy} mode={self.mode} seed={self.seed}"]
        for k in keys:
            if k in m:
                v = m[k]
                lines.append(f"  {k:<28} {v:.4g}" if isinstance(v, float) else f"  {k:<28} {v}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode, "policy": self.policy, "seed": self.seed, "config": self.config,
            "operations": [o.to_dict() for o in self.operations],
            "operation_dag": self.operation_dag.to_dict(),
            "logical_communication_graph": self.logical_communication_graph.to_dict(),
            "topology": self.topology.to_dict(),
            "initial_partition": {str(k): v for k, v in self.initial_partition.items()},
            "initial_mapping": self.initial_mapping,
            "routes": {str(k): r.to_dict() for k, r in self.routes.items()},
            "initial_routes": {str(k): r.to_dict() for k, r in self.initial_routes.items()},
            "execution_windows": [w.to_dict() for w in self.execution_windows],
            "scheduled_operations": [s.to_dict() for s in self.scheduled_operations],
            "resource_reservations": self.resource_reservations,
            "congestion_events": [e.to_dict() for e in self.congestion_events],
            "rerouting_events": [d.to_dict() for d in self.rerouting_events],
            "rerouting_decisions": [d.to_dict() for d in self.rerouting_decisions],
            "deferred_operations": [d.to_dict() for d in self.deferred_operations],
            "reconsidered_operations": self.reconsidered_operations,
            "repartition_events": [r.to_dict() for r in self.repartition_events],
            "final_mapping": self.final_mapping,
            "final_execution_plan": self.final_execution_plan.to_dict() if self.final_execution_plan else None,
            "network_statistics": self.network_statistics,
            "quantum_results": self.quantum_results,
            "metrics": self.metrics,
            "stage_seconds": self.stage_seconds,
            "seed_streams": self.seed_streams,
            "notes": self.notes,
        }

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=_json_default)

    def save(self, directory: str | Path, prefix: str = "") -> dict[str, Path]:
        """Write JSON + CSV artefacts into ``directory`` (which must already be chosen by the caller)."""
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        p = (prefix + "_") if prefix else ""
        files = {"result": d / f"{p}result.json", "metrics": d / f"{p}metrics.json",
                 "schedule": d / f"{p}schedule.csv", "congestion": d / f"{p}congestion_events.csv",
                 "reroutes": d / f"{p}rerouting_events.csv", "deferrals": d / f"{p}deferred_operations.csv",
                 "reservations": d / f"{p}reservations.csv", "trace": d / f"{p}operation_trace.csv"}
        files["result"].write_text(self.to_json(), encoding="utf-8")
        files["metrics"].write_text(json.dumps(self.metrics, indent=2, default=_json_default), encoding="utf-8")
        pd.DataFrame([s.to_dict() for s in self.scheduled_operations]).to_csv(files["schedule"], index=False)
        pd.DataFrame([e.to_dict() for e in self.congestion_events]).to_csv(files["congestion"], index=False)
        pd.DataFrame([_flat_decision(x) for x in self.rerouting_decisions]).to_csv(files["reroutes"], index=False)
        pd.DataFrame([x.to_dict() for x in self.deferred_operations]).to_csv(files["deferrals"], index=False)
        pd.DataFrame(self.resource_reservations).to_csv(files["reservations"], index=False)
        pd.DataFrame([o.to_dict() for o in self.operations]).to_csv(files["trace"], index=False)
        if self.routed_circuit is not None:
            try:
                files["routed_qasm"] = d / f"{p}routed_circuit.qasm"
                files["routed_qasm"].write_text(qasm3.dumps(self.routed_circuit), encoding="utf-8")
            except Exception as exc:  # serialization of exotic instructions must not lose the run
                self.notes.append(f"routed circuit could not be exported to OpenQASM 3: {exc}")
                files.pop("routed_qasm")
        return files


def _flat_decision(d: RerouteDecision) -> dict[str, Any]:
    out = d.to_dict()
    out["candidate_costs"] = json.dumps(out["candidate_costs"])
    out["candidate_routes"] = "|".join(out["candidate_routes"])
    return out


def _json_default(o: Any) -> Any:
    if hasattr(o, "to_dict"):
        return o.to_dict()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if hasattr(o, "value"):
        return o.value
    if hasattr(o, "item"):
        return o.item()
    return str(o)

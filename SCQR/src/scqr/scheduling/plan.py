"""Execution plan: the committed, validated schedule produced by the planner."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from scqr.circuit.dag import OperationDAG
from scqr.mapping.mapping import MappingChange
from scqr.resources.ledger import EPS, Reservation
from scqr.routing.routes import Route


class ExecutionKind(str, Enum):
    LOCAL = "local"      # all qubits on one QPU (incl. measurement / reset / delay)
    REMOTE = "remote"    # two-qubit gate across QPUs via entanglement + gate teleportation
    SYNC = "sync"        # barrier: zero-duration synchronisation point, consumes no resources
    MOVE = "move"        # state teleportation of a logical qubit (selective repartitioning)


@dataclass
class ScheduledOperation:
    operation_id: int
    label: str
    gate_type: str
    kind: ExecutionKind
    logical_qubits: tuple[int, ...]
    physical_qubits: tuple[str, ...]
    qpus: tuple[int, ...]
    window: int
    sequence: int                   # commit order; (start, sequence) is a valid topological order
    ready_time: float               # earliest start allowed by dependencies
    start: float
    end: float
    parameters: tuple[float, ...] = ()
    clbits: tuple[int, ...] = ()
    route: Route | None = None      # reserved route (remote / move only)
    initial_route: Route | None = None
    timing: dict[str, float] = field(default_factory=dict)
    reservations: list[Reservation] = field(default_factory=list)
    deferred: bool = False
    defer_duration: float = 0.0
    defer_retries: int = 0
    defer_reason: str = ""
    reroute_count: int = 0
    condition_id: int | None = None       # dynamic circuits: executes only if this condition holds
    condition_text: str | None = None
    condition_clbits: tuple[int, ...] = ()

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def rerouted(self) -> bool:
        return self.route is not None and self.initial_route is not None and self.route.nodes != self.initial_route.nodes

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id, "label": self.label, "gate_type": self.gate_type,
            "kind": self.kind.value, "logical_qubits": list(self.logical_qubits),
            "physical_qubits": list(self.physical_qubits), "qpus": list(self.qpus), "window": self.window,
            "sequence": self.sequence, "ready_time": self.ready_time, "start": self.start, "end": self.end,
            "duration": self.duration, "parameters": list(self.parameters), "clbits": list(self.clbits),
            "route": list(self.route.nodes) if self.route else None,
            "initial_route": list(self.initial_route.nodes) if self.initial_route else None,
            "rerouted": self.rerouted, "reroute_count": self.reroute_count, "timing": self.timing,
            "reservation_ids": [r.reservation_id for r in self.reservations],
            "condition": self.condition_text, "condition_clbits": list(self.condition_clbits),
            "deferred": self.deferred, "defer_duration": self.defer_duration,
            "defer_retries": self.defer_retries, "defer_reason": self.defer_reason,
        }


@dataclass
class ExecutionPlan:
    policy: str
    operations: dict[int, ScheduledOperation]
    mapping_changes: list[MappingChange]
    initial_mapping: dict[str, Any]
    final_mapping: dict[str, Any]

    @property
    def makespan(self) -> float:
        return max((s.end for s in self.operations.values()), default=0.0)

    def ordered(self) -> list[ScheduledOperation]:
        """Operations in execution order ((start, commit sequence) - a valid topological order)."""
        return sorted(self.operations.values(), key=lambda s: (s.start, s.sequence))

    def of_kind(self, kind: ExecutionKind) -> list[ScheduledOperation]:
        return [s for s in self.ordered() if s.kind is kind]

    def validate(self, dag: OperationDAG) -> list[str]:
        """Check dependency order and per-qubit exclusivity. Returns problems (empty if valid)."""
        problems: list[str] = []
        for s in self.operations.values():
            if not (math.isfinite(s.start) and math.isfinite(s.end)):
                problems.append(f"operation {s.operation_id} has non-finite time [{s.start}, {s.end})")
        for op in dag:
            s = self.operations.get(op.operation_id)
            if s is None:
                problems.append(f"operation {op.operation_id} ({op.label}) is not scheduled")
                continue
            for p in op.predecessors:
                ps = self.operations.get(p)
                if ps is not None and s.start < ps.end - EPS:
                    problems.append(f"operation {op.operation_id} starts at {s.start:g} before predecessor "
                                    f"{p} ends at {ps.end:g}")
        per_qubit: dict[int, list[ScheduledOperation]] = {}
        for s in self.operations.values():
            if s.kind is ExecutionKind.SYNC:
                continue
            for q in s.logical_qubits:
                per_qubit.setdefault(q, []).append(s)
        for q, items in per_qubit.items():
            items.sort(key=lambda s: (s.start, s.sequence))
            for a, b in zip(items, items[1:]):
                if b.start < a.end - EPS:
                    problems.append(f"q{q}: operations {a.operation_id} [{a.start:g},{a.end:g}) and "
                                    f"{b.operation_id} [{b.start:g},{b.end:g}) overlap")
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy, "makespan": self.makespan,
            "operations": [s.to_dict() for s in self.ordered()],
            "mapping_changes": [c.to_dict() for c in self.mapping_changes],
            "initial_mapping": self.initial_mapping, "final_mapping": self.final_mapping,
        }

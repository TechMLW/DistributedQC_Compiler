"""Canonical operation model.

An :class:`Operation` is one concrete instruction of the workload. Operations
are never merged: ``CX(q0,q5)`` appearing twice yields two operations with
distinct ``operation_id`` values. Aggregated views (e.g. interaction counts)
exist only in derived structures such as the logical communication graph.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from scqr.errors import UnsupportedOperationError


class OperationKind(str, Enum):
    SINGLE_QUBIT = "single_qubit"
    TWO_QUBIT = "two_qubit"
    MEASUREMENT = "measurement"
    RESET = "reset"
    BARRIER = "barrier"
    DELAY = "delay"


class OperationStatus(str, Enum):
    PARSED = "parsed"          # extracted from the circuit
    ANALYZED = "analyzed"      # dependencies / layer / earliest start computed
    SCHEDULED = "scheduled"    # committed to the execution plan
    DEFERRED = "deferred"      # scheduled later than its earliest feasible time due to resources
    EXECUTED = "executed"      # completed in a backend simulation
    FAILED = "failed"          # could not be scheduled


@dataclass(frozen=True)
class GateSpec:
    name: str              # canonical lower-case name (== Qiskit instruction name)
    display: str           # human-readable name, e.g. "CX"
    num_qubits: int        # 0 means "any number" (barrier)
    num_params: int
    kind: OperationKind


_SPECS: tuple[GateSpec, ...] = (
    GateSpec("id", "I", 1, 0, OperationKind.SINGLE_QUBIT),
    GateSpec("x", "X", 1, 0, OperationKind.SINGLE_QUBIT),
    GateSpec("y", "Y", 1, 0, OperationKind.SINGLE_QUBIT),
    GateSpec("z", "Z", 1, 0, OperationKind.SINGLE_QUBIT),
    GateSpec("h", "H", 1, 0, OperationKind.SINGLE_QUBIT),
    GateSpec("s", "S", 1, 0, OperationKind.SINGLE_QUBIT),
    GateSpec("sdg", "Sdg", 1, 0, OperationKind.SINGLE_QUBIT),
    GateSpec("t", "T", 1, 0, OperationKind.SINGLE_QUBIT),
    GateSpec("tdg", "Tdg", 1, 0, OperationKind.SINGLE_QUBIT),
    GateSpec("sx", "SX", 1, 0, OperationKind.SINGLE_QUBIT),
    GateSpec("sxdg", "SXdg", 1, 0, OperationKind.SINGLE_QUBIT),
    GateSpec("rx", "RX", 1, 1, OperationKind.SINGLE_QUBIT),
    GateSpec("ry", "RY", 1, 1, OperationKind.SINGLE_QUBIT),
    GateSpec("rz", "RZ", 1, 1, OperationKind.SINGLE_QUBIT),
    GateSpec("u", "U", 1, 3, OperationKind.SINGLE_QUBIT),
    GateSpec("cx", "CX", 2, 0, OperationKind.TWO_QUBIT),
    GateSpec("cz", "CZ", 2, 0, OperationKind.TWO_QUBIT),
    GateSpec("swap", "SWAP", 2, 0, OperationKind.TWO_QUBIT),
    GateSpec("ecr", "ECR", 2, 0, OperationKind.TWO_QUBIT),
    GateSpec("measure", "Measure", 1, 0, OperationKind.MEASUREMENT),
    GateSpec("reset", "Reset", 1, 0, OperationKind.RESET),
    GateSpec("barrier", "Barrier", 0, 0, OperationKind.BARRIER),
    GateSpec("delay", "Delay", 1, 1, OperationKind.DELAY),
)

GATE_SPECS: dict[str, GateSpec] = {s.name: s for s in _SPECS}
ALIASES: dict[str, str] = {"cnot": "cx", "i": "id", "identity": "id", "u3": "u", "measurement": "measure"}
# Gates the normalization stage decomposes into (barrier/measure/reset/delay are kept natively).
BASIS_GATES: tuple[str, ...] = tuple(s.name for s in _SPECS
                                     if s.kind in (OperationKind.SINGLE_QUBIT, OperationKind.TWO_QUBIT))


def canonical_gate_name(name: str) -> str:
    key = name.strip().lower()
    key = ALIASES.get(key, key)
    if key not in GATE_SPECS:
        raise UnsupportedOperationError(f"gate '{name}' is not in the supported gate set {sorted(GATE_SPECS)}")
    return key


@dataclass(frozen=True)
class Dependency:
    """``predecessor`` must complete before the dependent operation starts."""

    predecessor: int
    reason: str  # e.g. "qubit q3", "clbit c0"


@dataclass
class Operation:
    """One concrete operation of the workload.

    Identity fields (``operation_id``, ``gate_type``, ``logical_qubits``,
    ``parameters``, ``clbits``, ``source_index``) never change after parsing.
    Analysis fields are filled by :class:`scqr.circuit.dag.OperationDAG`:
    ``earliest_start`` and ``duration`` there are *nominal* values computed
    with local gate durations only (a lower bound before routing). Plan-level
    timing lives in :class:`scqr.scheduling.plan.ScheduledOperation`.
    """

    operation_id: int
    gate_type: str
    logical_qubits: tuple[int, ...]
    parameters: tuple[float, ...] = ()
    clbits: tuple[int, ...] = ()
    source_index: int = -1
    decomposed_from: str | None = None
    # classical condition (dynamic circuits): index into ParsedCircuit.conditions, the clbits it reads,
    # and a readable form. ``None`` = unconditional.
    condition_id: int | None = None
    condition_clbits: tuple[int, ...] = ()
    condition_text: str | None = None
    dependencies: list[Dependency] = field(default_factory=list)
    predecessors: tuple[int, ...] = ()
    successors: tuple[int, ...] = ()
    layer: int | None = None
    earliest_start: float | None = None
    duration: float | None = None
    status: OperationStatus = OperationStatus.PARSED

    def __post_init__(self) -> None:
        self.gate_type = canonical_gate_name(self.gate_type)
        spec = GATE_SPECS[self.gate_type]
        self.logical_qubits = tuple(int(q) for q in self.logical_qubits)
        self.parameters = tuple(float(p) for p in self.parameters)
        self.clbits = tuple(int(c) for c in self.clbits)
        self.condition_clbits = tuple(int(c) for c in self.condition_clbits)
        if spec.num_qubits and len(self.logical_qubits) != spec.num_qubits:
            raise UnsupportedOperationError(
                f"{spec.display} acts on {spec.num_qubits} qubit(s), got {self.logical_qubits}")
        if not self.logical_qubits:
            raise UnsupportedOperationError(f"{spec.display} must act on at least one qubit")
        if len(set(self.logical_qubits)) != len(self.logical_qubits):
            raise UnsupportedOperationError(f"{spec.display} has repeated qubits {self.logical_qubits}")
        if len(self.parameters) != spec.num_params:
            raise UnsupportedOperationError(
                f"{spec.display} takes {spec.num_params} parameter(s), got {self.parameters}")
        if self.gate_type == "measure" and len(self.clbits) != 1:
            raise UnsupportedOperationError("Measure requires exactly one classical bit")

    # ------------------------------------------------------------ properties
    @property
    def spec(self) -> GateSpec:
        return GATE_SPECS[self.gate_type]

    @property
    def kind(self) -> OperationKind:
        return self.spec.kind

    @property
    def is_two_qubit(self) -> bool:
        return self.kind is OperationKind.TWO_QUBIT

    @property
    def requires_interaction(self) -> bool:
        """True for operations whose qubits must physically interact (candidates for remote execution).

        Barriers span several qubits but are synchronisation points, not interactions.
        """
        return self.is_two_qubit

    @property
    def is_conditional(self) -> bool:
        return self.condition_id is not None

    @property
    def label(self) -> str:
        qs = ",".join(f"q{q}" for q in self.logical_qubits)
        if self.parameters and self.gate_type != "delay":
            ps = ",".join(f"{p:.4g}" for p in self.parameters)
            base = f"{self.spec.display}({ps})({qs})"
        else:
            base = f"{self.spec.display}({qs})"
        return f"if[{self.condition_text}] {base}" if self.is_conditional else base

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "gate_type": self.gate_type,
            "label": self.label,
            "logical_qubits": list(self.logical_qubits),
            "parameters": list(self.parameters),
            "clbits": list(self.clbits),
            "source_index": self.source_index,
            "decomposed_from": self.decomposed_from,
            "condition": self.condition_text,
            "condition_clbits": list(self.condition_clbits),
            "dependencies": [{"predecessor": d.predecessor, "reason": d.reason} for d in self.dependencies],
            "predecessors": list(self.predecessors),
            "successors": list(self.successors),
            "layer": self.layer,
            "earliest_start": self.earliest_start,
            "duration": self.duration,
            "status": self.status.value,
        }

    def __repr__(self) -> str:
        return f"Operation#{self.operation_id}<{self.label}>"

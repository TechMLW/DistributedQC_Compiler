"""Qiskit circuit / explicit operation list -> canonical operations.

Pipeline stage: *Circuit parsing* and *normalization*.

Supported instructions are kept exactly as written. An unsupported instruction
(e.g. ``ccx``, ``unitary``) is decomposed **on its own** into the supported
basis with Qiskit's transpiler, and each resulting operation records which
source instruction it came from (``source_index`` / ``decomposed_from``).
Decomposing instruction-by-instruction (instead of transpiling the whole
circuit) keeps the original instruction order and identity intact.

Classically controlled operations and control flow (``if_test``, loops,
``switch``) are rejected explicitly: SCQR's operation model is a static DAG.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ControlFlowOp, Instruction

from scqr.circuit.gates import make_gate
from scqr.circuit.operations import (
    BASIS_GATES, GATE_SPECS, ALIASES, Operation, OperationKind, canonical_gate_name,
)
from scqr.errors import CircuitParseError, UnsupportedOperationError

_NATIVE_NON_UNITARY = ("measure", "reset", "barrier", "delay")
_TIME_UNIT_TO_NS = {"s": 1e9, "ms": 1e6, "us": 1e3, "µs": 1e3, "ns": 1.0, "ps": 1e-3}


@dataclass
class ParsedCircuit:
    """Result of parsing: the original circuit, its normalized form and the operations."""

    original: QuantumCircuit
    normalized: QuantumCircuit
    operations: list[Operation]
    decompositions: dict[int, str] = field(default_factory=dict)  # source index -> original gate name

    @property
    def num_qubits(self) -> int:
        return self.normalized.num_qubits

    @property
    def num_clbits(self) -> int:
        return self.normalized.num_clbits


class CircuitParser:
    """Converts Qiskit circuits (or explicit operation lists) into :class:`Operation` objects."""

    def __init__(self, dt: float = 1.0, seed: int | None = None) -> None:
        self.dt = dt
        self.seed = seed

    # ------------------------------------------------------------------ API
    def parse(self, workload: QuantumCircuit | Sequence[Any]) -> ParsedCircuit:
        if isinstance(workload, QuantumCircuit):
            return self.parse_circuit(workload)
        if isinstance(workload, (list, tuple)):
            return self.parse_circuit(circuit_from_operations(workload))
        raise CircuitParseError(
            f"workload must be a QuantumCircuit or a list of operations, got {type(workload).__name__}")

    def parse_circuit(self, circuit: QuantumCircuit) -> ParsedCircuit:
        if circuit.num_qubits == 0:
            raise CircuitParseError("circuit has no qubits")
        normalized = circuit.copy_empty_like()
        operations: list[Operation] = []
        decompositions: dict[int, str] = {}

        for src_idx, ci in enumerate(circuit.data):
            op = ci.operation
            qubits = [circuit.find_bit(q).index for q in ci.qubits]
            clbits = [circuit.find_bit(c).index for c in ci.clbits]
            self._reject_unsupported_semantics(op, src_idx)
            name = ALIASES.get(op.name, op.name)

            if name in GATE_SPECS:
                params = self._params(op, name, src_idx)
                normalized.append(op, [normalized.qubits[q] for q in qubits],
                                  [normalized.clbits[c] for c in clbits])
                operations.append(self._make_op(len(operations), name, qubits, params, clbits, src_idx, None))
                continue

            # --- decomposition of an unsupported instruction (on its own)
            decompositions[src_idx] = op.name
            for sub_name, sub_qubits, sub_params, sub_inst in self._decompose(op, len(qubits), src_idx):
                mapped_q = [qubits[i] for i in sub_qubits]
                normalized.append(sub_inst, [normalized.qubits[q] for q in mapped_q])
                operations.append(self._make_op(len(operations), sub_name, mapped_q, sub_params, [],
                                                src_idx, op.name))

        return ParsedCircuit(original=circuit, normalized=normalized, operations=operations,
                             decompositions=decompositions)

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _reject_unsupported_semantics(op: Instruction, src_idx: int) -> None:
        if isinstance(op, ControlFlowOp):
            raise UnsupportedOperationError(
                f"instruction {src_idx} ('{op.name}') is control flow; SCQR requires a static circuit. "
                "Use deferred measurement (quantum-controlled gates) instead of classical feed-forward.")
        if getattr(op, "condition", None) is not None:
            raise UnsupportedOperationError(f"instruction {src_idx} ('{op.name}') is classically conditioned")

    def _params(self, op: Instruction, name: str, src_idx: int) -> list[float]:
        if name == "delay":
            unit = getattr(op, "unit", "dt")
            duration = float(op.params[0])
            if unit == "dt":
                return [duration * self.dt]
            if unit not in _TIME_UNIT_TO_NS:
                raise UnsupportedOperationError(f"instruction {src_idx}: unsupported delay unit '{unit}'")
            return [duration * _TIME_UNIT_TO_NS[unit]]
        if name in _NATIVE_NON_UNITARY:
            return []
        values = []
        for p in op.params:
            try:
                values.append(float(p))
            except (TypeError, ValueError) as exc:
                raise CircuitParseError(
                    f"instruction {src_idx} ('{op.name}') has unbound parameter {p}; "
                    "bind parameters with QuantumCircuit.assign_parameters() first") from exc
        return values

    def _decompose(self, op: Instruction, n_qubits: int, src_idx: int):
        if op.num_clbits:
            raise UnsupportedOperationError(
                f"instruction {src_idx} ('{op.name}') uses classical bits and is not in the supported set")
        tmp = QuantumCircuit(n_qubits)
        tmp.append(op, list(range(n_qubits)))
        try:
            dec = transpile(tmp, basis_gates=list(BASIS_GATES), optimization_level=0,
                            seed_transpiler=self.seed)
        except Exception as exc:  # transpiler errors are re-raised with context
            raise UnsupportedOperationError(
                f"instruction {src_idx} ('{op.name}') could not be decomposed into {BASIS_GATES}: {exc}") from exc
        if dec.layout is not None:  # no coupling map is given, so no layout/routing must be applied
            raise UnsupportedOperationError(
                f"decomposition of instruction {src_idx} ('{op.name}') unexpectedly applied a qubit layout")
        for ci in dec.data:
            sub = ci.operation
            sub_name = ALIASES.get(sub.name, sub.name)
            if sub_name not in GATE_SPECS or GATE_SPECS[sub_name].kind not in (
                    OperationKind.SINGLE_QUBIT, OperationKind.TWO_QUBIT):
                raise UnsupportedOperationError(
                    f"decomposition of instruction {src_idx} ('{op.name}') produced unsupported '{sub.name}'")
            sub_qubits = [dec.find_bit(q).index for q in ci.qubits]
            yield sub_name, sub_qubits, self._params(sub, sub_name, src_idx), sub

    @staticmethod
    def _make_op(op_id: int, name: str, qubits: list[int], params: list[float], clbits: list[int],
                 src_idx: int, decomposed_from: str | None) -> Operation:
        return Operation(operation_id=op_id, gate_type=name, logical_qubits=tuple(qubits),
                         parameters=tuple(params), clbits=tuple(clbits), source_index=src_idx,
                         decomposed_from=decomposed_from)


# ---------------------------------------------------------------------------
# explicit operation-list input
# ---------------------------------------------------------------------------
def _normalize_entry(entry: Any, idx: int) -> tuple[str, list[int], list[float], list[int]]:
    if isinstance(entry, Operation):
        return entry.gate_type, list(entry.logical_qubits), list(entry.parameters), list(entry.clbits)
    if isinstance(entry, Mapping):
        unknown = set(entry) - {"gate", "qubits", "params", "parameters", "clbits", "clbit"}
        if unknown:
            raise CircuitParseError(f"operation {idx}: unknown keys {sorted(unknown)}")
        if "gate" not in entry or "qubits" not in entry:
            raise CircuitParseError(f"operation {idx}: requires 'gate' and 'qubits'")
        qubits = entry["qubits"]
        qubits = [qubits] if isinstance(qubits, int) else list(qubits)
        params = list(entry.get("params", entry.get("parameters", [])))
        clbits = entry.get("clbits", entry.get("clbit", []))
        clbits = [clbits] if isinstance(clbits, int) else list(clbits)
        return str(entry["gate"]), qubits, params, clbits
    if isinstance(entry, (tuple, list)) and entry and isinstance(entry[0], str):
        # ("cx", [0, 5]) | ("ry", [5], [0.4]) | ("measure", [0], [], [0])
        name = entry[0]
        qubits = entry[1] if len(entry) > 1 else []
        qubits = [qubits] if isinstance(qubits, int) else list(qubits)
        params = list(entry[2]) if len(entry) > 2 else []
        clbits = list(entry[3]) if len(entry) > 3 else []
        return name, qubits, params, clbits
    raise CircuitParseError(f"operation {idx}: unrecognised entry {entry!r}")


def circuit_from_operations(operations: Iterable[Any], num_qubits: int | None = None,
                            num_clbits: int | None = None) -> QuantumCircuit:
    """Build a :class:`QuantumCircuit` from an explicit operation list.

    Accepted entry forms::

        {"gate": "cx", "qubits": [0, 5]}
        {"gate": "ry", "qubits": [5], "params": [0.4]}
        {"gate": "measure", "qubits": [0], "clbits": [0]}
        ("cx", [0, 5])
        ("rz", [1], [0.3])

    Measurements without explicit clbits measure qubit ``q`` into clbit ``q``.
    Delay parameters are durations in simulation time units (ns).
    """
    entries = [_normalize_entry(e, i) for i, e in enumerate(operations)]
    if not entries:
        raise CircuitParseError("operation list is empty")
    for i, (name, qubits, params, clbits) in enumerate(entries):
        if canonical_gate_name(name) == "measure" and not clbits:
            entries[i] = (name, qubits, params, list(qubits))
    max_q = max((q for _, qs, _, _ in entries for q in qs), default=-1)
    max_c = max((c for _, _, _, cs in entries for c in cs), default=-1)
    nq = num_qubits if num_qubits is not None else max_q + 1
    nc = num_clbits if num_clbits is not None else max_c + 1
    if max_q >= nq:
        raise CircuitParseError(f"operation uses qubit {max_q} but num_qubits={nq}")
    qc = QuantumCircuit(nq, nc) if nc > 0 else QuantumCircuit(nq)
    for i, (name, qubits, params, clbits) in enumerate(entries):
        key = canonical_gate_name(name)
        if any(q < 0 for q in qubits):
            raise CircuitParseError(f"operation {i}: negative qubit index")
        if key == "measure":
            if len(qubits) != 1 or len(clbits) != 1:
                raise CircuitParseError(f"operation {i}: measure takes one qubit and one clbit")
            qc.measure(qubits[0], clbits[0])
        elif key == "reset":
            qc.reset(qubits)
        elif key == "barrier":
            qc.barrier(qubits)
        elif key == "delay":
            if len(params) != 1:
                raise CircuitParseError(f"operation {i}: delay requires one duration parameter")
            qc.delay(float(params[0]), qubits, unit="ns")
        else:
            qc.append(make_gate(key, params), qubits)
    return qc

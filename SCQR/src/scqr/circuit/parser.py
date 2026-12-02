"""Qiskit circuit / explicit operation list -> canonical operations.

Pipeline stage: *Circuit parsing* and *normalization*.

Supported instructions are kept exactly as written. An unsupported instruction
(e.g. ``ccx``, ``unitary``) is decomposed **on its own** into the supported
basis with Qiskit's transpiler, and each resulting operation records which
source instruction it came from (``source_index`` / ``decomposed_from``).
Decomposing instruction-by-instruction (instead of transpiling the whole
circuit) keeps the original instruction order and identity intact.

Dynamic circuits (classical feed-forward) are supported by *flattening* control
flow into conditional operations:

* ``if_test`` / ``if_else``  - body operations get the condition, else-body
  operations its negation (nested blocks AND their conditions);
* ``switch``                - each case becomes ``target == v1 or target == v2 ...``;
  the default case is the negation of all listed cases;
* ``for_loop``              - unrolled (the loop parameter is bound per iteration);
* ``box``                   - inlined.

Every condition is a Qiskit classical expression over the circuit's own clbits /
registers, stored once in :attr:`ParsedCircuit.conditions` and referenced by
``Operation.condition_id``. Rejected explicitly: ``while_loop``, ``break`` /
``continue`` (unbounded or data-dependent control), standalone classical
variables, and blocks that write their own condition bits (per-operation
condition evaluation would then differ from block-entry evaluation).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from qiskit import QuantumCircuit, transpile
from qiskit.circuit import (
    BoxOp, BreakLoopOp, Clbit, ClassicalRegister, ContinueLoopOp, ControlFlowOp, ForLoopOp, IfElseOp,
    Instruction, SwitchCaseOp, WhileLoopOp,
)
from qiskit.circuit.classical import expr
from qiskit.circuit.controlflow import CASE_DEFAULT

from scqr.circuit.gates import make_gate
from scqr.circuit.operations import (
    BASIS_GATES, GATE_SPECS, ALIASES, Operation, OperationKind, canonical_gate_name,
)
from scqr.errors import CircuitParseError, UnsupportedOperationError

_NATIVE_NON_UNITARY = ("measure", "reset", "barrier", "delay")
_TIME_UNIT_TO_NS = {"s": 1e9, "ms": 1e6, "us": 1e3, "µs": 1e3, "ns": 1.0, "ps": 1e-3}


@dataclass(frozen=True)
class ConditionSpec:
    """A classical condition shared by the operations of one control-flow branch."""

    expression: expr.Expr       # over the original circuit's clbits / registers
    clbits: tuple[int, ...]     # global clbit indices read
    text: str


@dataclass
class ParsedCircuit:
    """Result of parsing: the original circuit, its normalized form and the operations."""

    original: QuantumCircuit
    normalized: QuantumCircuit
    operations: list[Operation]
    decompositions: dict[int, str] = field(default_factory=dict)  # source index -> original gate name
    conditions: list[ConditionSpec] = field(default_factory=list)

    @property
    def num_qubits(self) -> int:
        return self.normalized.num_qubits

    @property
    def num_clbits(self) -> int:
        return self.normalized.num_clbits

    @property
    def is_dynamic(self) -> bool:
        return bool(self.conditions)


class CircuitParser:
    """Converts Qiskit circuits (or explicit operation lists) into :class:`Operation` objects."""

    def __init__(self, dt: float = 1.0, seed: int | None = None, decompose_swaps: bool = False) -> None:
        self.dt = dt
        self.seed = seed
        # SWAP = CX(a,b) CX(b,a) CX(a,b): used when the network cannot carry the 2 concurrent EPR pairs
        # a remote SWAP needs (the computation is identical; each CX needs a single EPR pair)
        self.decompose_swaps = decompose_swaps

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
        if list(circuit.iter_vars()) or list(getattr(circuit, "iter_stretches", lambda: [])()):
            raise UnsupportedOperationError("standalone classical variables / stretches are not supported; "
                                            "condition on clbits or classical registers")
        self._circuit = circuit
        self._normalized = circuit.copy_empty_like()
        self._ops: list[Operation] = []
        self._decompositions: dict[int, str] = {}
        self._conditions: list[ConditionSpec] = []
        self._cond_index: dict[int, int] = {}
        for src_idx, ci in enumerate(circuit.data):
            self._walk_instruction(ci, src_idx, None)
        return ParsedCircuit(original=circuit, normalized=self._normalized, operations=self._ops,
                             decompositions=self._decompositions, conditions=self._conditions)

    # ------------------------------------------------------------- control flow
    def _walk_instruction(self, ci, src_idx: int, cond: expr.Expr | None) -> None:
        op = ci.operation
        if isinstance(op, IfElseOp):
            c = self._as_expr(op.condition, src_idx)
            self._guard_writes(op.blocks, c, src_idx, op.name)
            self._walk_block(op.blocks[0], src_idx, self._and(cond, c))
            if len(op.blocks) > 1 and op.blocks[1] is not None:
                self._walk_block(op.blocks[1], src_idx, self._and(cond, expr.logic_not(c)))
        elif isinstance(op, SwitchCaseOp):
            target = op.target
            listed: list[expr.Expr] = []
            cases = list(op.cases_specifier())
            for values, block in cases:
                real = [v for v in values if v is not CASE_DEFAULT]
                listed += [expr.equal(target, v) for v in real]
            for values, block in cases:
                is_default = any(v is CASE_DEFAULT for v in values)
                if is_default:
                    c = expr.logic_not(self._or(listed)) if listed else None
                else:
                    c = self._or([expr.equal(target, v) for v in values])
                if is_default and c is None:
                    self._walk_block(block, src_idx, cond)  # switch with only a default case
                    continue
                self._guard_writes([block], c, src_idx, op.name)
                self._walk_block(block, src_idx, self._and(cond, c))
        elif isinstance(op, ForLoopOp):
            indexset, param, body = op.params
            for i in indexset:
                b = body.assign_parameters({param: i}) if param is not None else body
                self._walk_block(b, src_idx, cond)
        elif isinstance(op, BoxOp):
            self._walk_block(op.blocks[0], src_idx, cond)
        elif isinstance(op, (WhileLoopOp, BreakLoopOp, ContinueLoopOp)):
            raise UnsupportedOperationError(
                f"instruction {src_idx} ('{op.name}') has data-dependent iteration count; SCQR schedules a "
                "bounded operation DAG. Unroll the loop or use a for_loop with a fixed index set.")
        elif isinstance(op, ControlFlowOp):
            raise UnsupportedOperationError(f"instruction {src_idx}: unsupported control flow '{op.name}'")
        else:
            self._leaf(ci, src_idx, cond)

    def _walk_block(self, block: QuantumCircuit, src_idx: int, cond: expr.Expr | None) -> None:
        for ci in block.data:
            self._walk_instruction(ci, src_idx, cond)

    @staticmethod
    def _and(a: expr.Expr | None, b: expr.Expr) -> expr.Expr:
        return b if a is None else expr.logic_and(a, b)

    @staticmethod
    def _or(items: list[expr.Expr]) -> expr.Expr:
        out = items[0]
        for e in items[1:]:
            out = expr.logic_or(out, e)
        return out

    def _as_expr(self, condition, src_idx: int) -> expr.Expr:
        if isinstance(condition, tuple):
            return expr.lift_legacy_condition(condition)
        if isinstance(condition, expr.Expr):
            return condition
        raise UnsupportedOperationError(f"instruction {src_idx}: unsupported condition {condition!r}")

    def _clbits_of(self, e: expr.Expr, src_idx: int) -> tuple[int, ...]:
        bits: set[int] = set()
        for v in expr.iter_vars(e):
            target = v.var
            if isinstance(target, Clbit):
                bits.add(self._circuit.find_bit(target).index)
            elif isinstance(target, ClassicalRegister):
                bits.update(self._circuit.find_bit(b).index for b in target)
            else:
                raise UnsupportedOperationError(
                    f"instruction {src_idx}: condition uses standalone variable '{v.name}'")
        return tuple(sorted(bits))

    def _guard_writes(self, blocks: Iterable[QuantumCircuit | None], c: expr.Expr, src_idx: int, name: str) -> None:
        read = set(self._clbits_of(c, src_idx))
        for block in blocks:
            if block is None:
                continue
            for written in self._written_clbits(block):
                if written in read:
                    raise UnsupportedOperationError(
                        f"instruction {src_idx} ('{name}') writes clbit {written} that its own condition reads; "
                        "measure into a different clbit inside the block")

    def _written_clbits(self, block: QuantumCircuit) -> set[int]:
        out: set[int] = set()
        for ci in block.data:
            if isinstance(ci.operation, ControlFlowOp):
                for b in ci.operation.blocks:
                    if b is not None:
                        out |= self._written_clbits(b)
            elif ci.operation.name == "measure":
                out.update(self._circuit.find_bit(c).index for c in ci.clbits)
        return out

    def _condition_id(self, cond: expr.Expr | None, src_idx: int) -> int | None:
        if cond is None:
            return None
        key = id(cond)
        if key not in self._cond_index:
            self._cond_index[key] = len(self._conditions)
            self._conditions.append(ConditionSpec(cond, self._clbits_of(cond, src_idx), self._format(cond)))
        return self._cond_index[key]

    def _format(self, e: expr.Expr) -> str:
        if isinstance(e, expr.Var):
            t = e.var
            if isinstance(t, Clbit):
                return f"c{self._circuit.find_bit(t).index}"
            if isinstance(t, ClassicalRegister):
                return t.name
            return str(e.name)
        if isinstance(e, expr.Value):
            return str(int(e.value)) if isinstance(e.value, bool) else str(e.value)
        if isinstance(e, expr.Unary):
            sym = {expr.Unary.Op.LOGIC_NOT: "!", expr.Unary.Op.BIT_NOT: "~"}.get(e.op, e.op.name)
            return f"{sym}({self._format(e.operand)})"
        if isinstance(e, expr.Binary):
            B = expr.Binary.Op
            sym = {B.EQUAL: "==", B.NOT_EQUAL: "!=", B.LOGIC_AND: "&&", B.LOGIC_OR: "||", B.BIT_AND: "&",
                   B.BIT_OR: "|", B.BIT_XOR: "^", B.LESS: "<", B.LESS_EQUAL: "<=", B.GREATER: ">",
                   B.GREATER_EQUAL: ">="}.get(e.op, e.op.name)
            return f"({self._format(e.left)} {sym} {self._format(e.right)})"
        if isinstance(e, expr.Cast):
            return self._format(e.operand)
        return str(e)

    # ------------------------------------------------------------- leaves
    def _append_normalized(self, inst: Instruction, qubits: list[int], clbits: list[int],
                           cond: expr.Expr | None) -> None:
        n = self._normalized
        qargs = [n.qubits[q] for q in qubits]
        cargs = [n.clbits[c] for c in clbits]
        if cond is None:
            n.append(inst, qargs, cargs)
        else:
            with n.if_test(cond):
                n.append(inst, qargs, cargs)

    def _leaf(self, ci, src_idx: int, cond: expr.Expr | None) -> None:
        op = ci.operation
        circuit = self._circuit
        qubits = [circuit.find_bit(q).index for q in ci.qubits]
        clbits = [circuit.find_bit(c).index for c in ci.clbits]
        if getattr(op, "condition", None) is not None:  # legacy c_if (Qiskit < 2)
            cond = self._and(cond, self._as_expr(op.condition, src_idx))
        name = ALIASES.get(op.name, op.name)
        cid = self._condition_id(cond, src_idx)
        if name == "swap" and self.decompose_swaps:
            from qiskit.circuit.library import CXGate
            self._decompositions[src_idx] = "swap"
            a, b = qubits
            for x, y in ((a, b), (b, a), (a, b)):
                self._append_normalized(CXGate(), [x, y], [], cond)
                self._ops.append(self._make_op(len(self._ops), "cx", [x, y], [], [], src_idx, "swap", cid))
            return
        if name in GATE_SPECS:
            params = self._params(op, name, src_idx)
            self._append_normalized(op, qubits, clbits, cond)
            self._ops.append(self._make_op(len(self._ops), name, qubits, params, clbits, src_idx, None, cid))
            return
        self._decompositions[src_idx] = op.name
        for sub_name, sub_qubits, sub_params, sub_inst in self._decompose(op, len(qubits), src_idx):
            mapped_q = [qubits[i] for i in sub_qubits]
            self._append_normalized(sub_inst, mapped_q, [], cond)
            self._ops.append(self._make_op(len(self._ops), sub_name, mapped_q, sub_params, [], src_idx, op.name,
                                           cid))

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

    def _make_op(self, op_id: int, name: str, qubits: list[int], params: list[float], clbits: list[int],
                 src_idx: int, decomposed_from: str | None, condition_id: int | None) -> Operation:
        spec = self._conditions[condition_id] if condition_id is not None else None
        return Operation(operation_id=op_id, gate_type=name, logical_qubits=tuple(qubits),
                         parameters=tuple(params), clbits=tuple(clbits), source_index=src_idx,
                         decomposed_from=decomposed_from, condition_id=condition_id,
                         condition_clbits=spec.clbits if spec else (), condition_text=spec.text if spec else None)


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

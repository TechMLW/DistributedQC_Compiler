"""Compositional (scalable) validation of a distributed execution.

Simulating the whole routed circuit costs exponential time in its width
(data + communication qubits) and becomes impractical beyond ~20 qubits. The
routed circuit is, however, a *composition* of a few distributed gadgets, so
correctness can be established in two parts that scale to any circuit size:

1. **Gadget verification** - every distinct gadget the plan uses
   (remote CX / CZ / ECR / SWAP and MOVE, for each route length that occurs) is
   built with the same :class:`RoutedCircuitBuilder` code and checked on a tiny
   circuit: random product inputs are prepared, the gadget is applied, then the
   inverse of (ideal gate o preparation) is applied. The gadget is correct iff the
   data qubits always return to ``|0...0>`` (checked over several random inputs
   and shots, including every classical-feed-forward branch).
2. **Plan structure** - every operation of the circuit is scheduled exactly once,
   in dependency order, with per-qubit exclusivity, on the physical qubits the
   logical -> physical mapping assigns at that time (following every MOVE), and
   remote operations use routes between the right QPUs.

If both hold, the routed circuit implements the original circuit (each scheduled
operation is realised by a verified gadget on the correct qubits, in an order
that respects all dependencies). This is reported as ``compositional`` - it is
not a sampling comparison of the full circuit.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit.library import CXGate, CZGate, ECRGate, SwapGate, UGate
from qiskit_aer import AerSimulator

from scqr.backends.qiskit_routed import RoutedCircuitBuilder
from scqr.scheduling.plan import ExecutionKind, ExecutionPlan

_IDEAL = {"cx": CXGate(), "cz": CZGate(), "ecr": ECRGate(), "swap": SwapGate()}


@dataclass
class GadgetCheck:
    gate: str
    hops: int
    passed: bool
    trials: int
    shots: int
    failures: int = 0

    def to_dict(self) -> dict:
        return dict(vars(self))


@dataclass
class CompositionalReport:
    passed: bool
    gadgets: list[GadgetCheck] = field(default_factory=list)
    structural_problems: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"passed": self.passed, "gadgets": [g.to_dict() for g in self.gadgets],
                "structural_problems": self.structural_problems}


def _gadget_builder(hops: int, pairs: int) -> tuple[RoutedCircuitBuilder, QuantumCircuit, list]:
    """A builder wired to a line of ``hops + 1`` QPUs with one data qubit at each end."""
    data = QuantumRegister(2, "data")
    comm_regs = {q: QuantumRegister(2 * pairs, f"comm{q}") for q in range(hops + 1)}
    comm = {q: list(r) for q, r in comm_regs.items()}
    aux = ClassicalRegister(2, "aux")
    out = ClassicalRegister(2, "out")
    qc = QuantumCircuit(data, *comm_regs.values(), aux, out)
    b = RoutedCircuitBuilder.__new__(RoutedCircuitBuilder)
    b._ecr = RoutedCircuitBuilder._ecr_decomposition_cached()
    b._qc, b._aux, b._comm = qc, aux, comm
    b._slots = {"A": data[0], "B": data[1]}
    b._epr = 0
    b._swaps = 0
    return b, qc, [data[0], data[1]]


@functools.lru_cache(maxsize=None)
def verify_gadget(gate: str, hops: int, trials: int = 4, shots: int = 64, seed: int = 7) -> GadgetCheck:
    """Exact check of one distributed gadget against its ideal gate."""
    rng = np.random.default_rng(seed + 31 * hops + sum(map(ord, gate)))
    sim = AerSimulator(seed_simulator=seed, method="statevector")
    failures = 0
    nodes = tuple(range(hops + 1))
    pairs = 2 if gate == "swap" else 1
    for _ in range(trials):
        b, qc, (a, z) = _gadget_builder(hops, pairs)
        angles = [rng.uniform(0, 2 * np.pi, 3) for _ in range(2)]
        prep = [UGate(*angles[0]), UGate(*angles[1])]
        qc.append(prep[0], [a])
        qc.append(prep[1], [z])
        if gate == "move":
            b._remote_dispatch_move(a, z, nodes)
            # state of `a` now lives on `z`; undo the preparation there, `a` was reset by the teleport
            qc.append(prep[0].inverse(), [z])
        else:
            b._remote_dispatch(gate, a, z, nodes)
            check = QuantumCircuit(2)
            check.append(prep[0], [0])
            check.append(prep[1], [1])
            check.append(_IDEAL[gate], [0, 1])
            qc.compose(check.inverse(), qubits=[a, z], inplace=True)
        out = qc.cregs[-1]
        qc.measure(a, out[0])
        qc.measure(z, out[1])
        counts = sim.run(qc, shots=shots).result().get_counts()
        bad = sum(v for k, v in counts.items() if k.split()[0] != "00")
        failures += bad
    return GadgetCheck(gate, hops, failures == 0, trials, shots, failures)


def check_plan_structure(plan: ExecutionPlan, dag) -> list[str]:
    """Every operation exactly once, dependency order, exclusivity, and mapping-consistent placement."""
    problems = list(plan.validate(dag))
    scheduled = {oid for oid, s in plan.operations.items() if s.kind is not ExecutionKind.MOVE}
    missing = set(dag.operations) - scheduled
    extra = scheduled - set(dag.operations)
    if missing:
        problems.append(f"operations never scheduled: {sorted(missing)[:10]}")
    if extra:
        problems.append(f"scheduled operations not in the circuit: {sorted(extra)[:10]}")
    where = {int(l): e["physical"] for l, e in plan.initial_mapping.items()}
    qpu_of = lambda pid: int(pid.split(":")[0][3:])
    for s in plan.ordered():
        if s.kind is ExecutionKind.MOVE:
            q = s.logical_qubits[0]
            if where.get(q) != s.physical_qubits[0]:
                problems.append(f"move {s.operation_id}: q{q} expected at {where.get(q)}, not {s.physical_qubits[0]}")
            where[q] = s.physical_qubits[1]
            continue
        expected = tuple(where[q] for q in s.logical_qubits)
        if expected != tuple(s.physical_qubits):
            problems.append(f"operation {s.operation_id} ({s.label}) runs on {s.physical_qubits}, "
                            f"mapping says {expected}")
        qpus = [qpu_of(p) for p in s.physical_qubits]
        if s.kind is ExecutionKind.REMOTE:
            if s.route is None or (s.route.source, s.route.destination) != (qpus[0], qpus[1]):
                problems.append(f"operation {s.operation_id}: route {s.route} does not join QPUs {qpus}")
        elif s.kind is ExecutionKind.LOCAL and len(set(qpus)) != 1:
            problems.append(f"local operation {s.operation_id} spans QPUs {qpus}")
    final = {int(l): e["physical"] for l, e in plan.final_mapping.items()}
    if final != where:
        problems.append("final mapping does not match the sequence of moves")
    return problems


def validate_compositionally(plan: ExecutionPlan, dag) -> CompositionalReport:
    gadgets = sorted({(s.gate_type, s.route.hops) for s in plan.operations.values()
                      if s.kind in (ExecutionKind.REMOTE, ExecutionKind.MOVE) and s.route is not None})
    checks = [verify_gadget(g, h) for g, h in gadgets]
    problems = check_plan_structure(plan, dag)
    return CompositionalReport(all(c.passed for c in checks) and not problems, checks, problems)

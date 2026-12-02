"""Routed (distributed) Qiskit circuit construction.

The routed circuit is an *executable* Qiskit dynamic circuit over physical
registers that mirrors the final execution plan:

* one data register per QPU (``qpu{Q}_data``), only the physical slots used;
* one communication register per QPU (``qpu{Q}_comm``);
* the original circuit's classical bits/registers (reused verbatim) plus a
  scratch register ``aux`` for protocol measurements (feed-forward via ``if_test``).

Conditional operations of dynamic circuits are emitted inside
``if_test(<original condition>)`` - for a remote gate the whole distributed
protocol (entanglement, swaps, teleportation) sits inside the condition.

Each scheduled operation is emitted in plan order (start time, commit order):

* **local** gates act on the physical qubits the plan assigned;
* **remote** CX/CZ/ECR use *gate teleportation* (cat-entangler/disentangler,
  Eisert et al. 2000) over an end-to-end EPR pair; ECR is first decomposed into
  local ``u`` gates around one CX. Remote SWAP uses two state teleportations
  (2 EPR pairs) followed by local swaps, matching ``timing.epr_pairs``;
* **multi-hop** routes create one EPR pair per hop and apply entanglement
  swapping (Bell measurement + Pauli correction) at each intermediate QPU;
* **moves** (repartitioning) teleport the state into a free physical slot.

Modelling boundary: EPR generation on a hop is written as ``H; CX`` between the
two communication qubits. That is a stand-in for the link's heralded
entanglement source, *not* an LOCC operation; every other step of the
protocol is local to one QPU plus classical feed-forward. Timing, noise and
link behaviour are simulated by the NetSquid backend, not here.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit import Qubit

from scqr.circuit.gates import make_gate
from scqr.circuit.parser import ParsedCircuit
from scqr.config import TimingConfig
from scqr.errors import ValidationError
from scqr.hardware.topology import NetworkTopology
from scqr.scheduling.plan import ExecutionKind, ExecutionPlan, ScheduledOperation


@dataclass
class RoutedCircuit:
    circuit: QuantumCircuit
    data_slots: dict[str, Qubit]                 # physical qubit id -> circuit qubit
    comm_qubits: dict[int, list[Qubit]]          # QPU -> communication qubits
    final_mapping: dict[int, str]                # logical qubit -> physical id at the end
    epr_pairs_used: int = 0
    swaps_performed: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def num_qubits(self) -> int:
        return self.circuit.num_qubits


def _comm_needed(plan: ExecutionPlan, epr_pairs: dict[str, int]) -> dict[int, int]:
    need: dict[int, int] = {}
    for s in plan.operations.values():
        if s.kind not in (ExecutionKind.REMOTE, ExecutionKind.MOVE) or s.route is None:
            continue
        p = epr_pairs.get(s.gate_type, 1)
        for q in (s.route.source, s.route.destination):
            need[q] = max(need.get(q, 0), p)
        for q in s.route.intermediates:
            need[q] = max(need.get(q, 0), 2 * p)
    return need


@functools.lru_cache(maxsize=1)
def _ecr_decomposition() -> list[tuple[str, list[int], list[float]]]:
    t = QuantumCircuit(2)
    t.ecr(0, 1)
    d = transpile(t, basis_gates=["cx", "u"], optimization_level=0)
    return [(ci.operation.name, [d.find_bit(q).index for q in ci.qubits], [float(p) for p in ci.operation.params])
            for ci in d.data]


class RoutedCircuitBuilder:
    def __init__(self, topology: NetworkTopology, timing: TimingConfig) -> None:
        self.topology = topology
        self.timing = timing
        self._ecr = _ecr_decomposition()

    @staticmethod
    def _ecr_decomposition_cached() -> list[tuple[str, list[int], list[float]]]:
        return _ecr_decomposition()

    def build(self, plan: ExecutionPlan, parsed: ParsedCircuit) -> RoutedCircuit:
        used_slots: dict[int, set[str]] = {}
        for s in plan.operations.values():
            for pid in s.physical_qubits:
                used_slots.setdefault(int(pid.split(":")[0][3:]), set()).add(pid)
        for entry in plan.initial_mapping.values():
            used_slots.setdefault(entry["qpu"], set()).add(entry["physical"])
        comm_need = _comm_needed(plan, self.timing.epr_pairs)

        regs: list = []
        data_slots: dict[str, Qubit] = {}
        comm: dict[int, list[Qubit]] = {}
        for q in sorted(self.topology.qpus):
            slots = sorted(used_slots.get(q, set()), key=lambda x: int(x.split(":p")[1]))
            if slots:
                reg = QuantumRegister(len(slots), f"qpu{q}_data")
                regs.append(reg)
                data_slots.update({sid: reg[i] for i, sid in enumerate(slots)})
            if comm_need.get(q):
                creg = QuantumRegister(comm_need[q], f"qpu{q}_comm")
                regs.append(creg)
                comm[q] = list(creg)
        # The original circuit's classical bits and registers are reused verbatim (same objects, same
        # order, first in the circuit), so measurement targets and dynamic-circuit conditions - tuples or
        # classical expressions - remain valid. Protocol measurements go to the trailing ``aux`` register.
        qc = QuantumCircuit(*regs, name="scqr_routed")
        qc.add_bits(parsed.original.clbits)
        for creg in parsed.original.cregs:
            qc.add_register(creg)
        aux = ClassicalRegister(2, "aux")
        qc.add_register(aux)
        self._qc, self._aux, self._comm, self._slots = qc, aux, comm, data_slots
        self._clbits = parsed.original.clbits
        self._epr = 0
        self._swaps = 0

        for s in plan.ordered():
            if s.condition_id is None:
                self._emit(s)
            else:
                with qc.if_test(parsed.conditions[s.condition_id].expression):
                    self._emit(s)
        final = {int(l): e["physical"] for l, e in plan.final_mapping.items()}
        return RoutedCircuit(qc, data_slots, comm, final, self._epr, self._swaps,
                             notes=["EPR generation is modelled as an ideal Bell-pair preparation between "
                                    "communication qubits (H+CX); all other protocol steps are local + "
                                    "classical feed-forward."])

    def _emit(self, s: ScheduledOperation) -> None:
        if s.kind is ExecutionKind.SYNC:
            self._qc.barrier([self._slots[p] for p in s.physical_qubits])
        elif s.kind is ExecutionKind.LOCAL:
            self._local(s)
        elif s.kind is ExecutionKind.REMOTE:
            self._remote(s)
        elif s.kind is ExecutionKind.MOVE:
            self._move(s)
        else:  # pragma: no cover
            raise ValidationError(f"unknown execution kind {s.kind}")

    # ------------------------------------------------------------ primitives
    def _local(self, s: ScheduledOperation) -> None:
        qs = [self._slots[p] for p in s.physical_qubits]
        g = s.gate_type
        if g == "measure":
            self._qc.measure(qs[0], self._clbits[s.clbits[0]])
        elif g == "reset":
            self._qc.reset(qs[0])
        elif g == "delay":
            self._qc.delay(s.parameters[0], qs[0], unit="ns")
        else:
            self._qc.append(make_gate(g, s.parameters), qs)

    def _epr_pair(self, route_nodes: tuple[int, ...], pair_index: int):
        """Create an end-to-end Bell pair over the route; returns (qubit at source, qubit at destination)."""
        qc, aux = self._qc, self._aux
        hops = list(zip(route_nodes, route_nodes[1:]))
        # comm qubit allocation: endpoints use index pair_index; intermediates 2*pair_index (+1)
        left_of: dict[int, Qubit] = {}
        right_of: dict[int, Qubit] = {}
        for i, (a, b) in enumerate(hops):
            qa = self._comm[a][pair_index] if i == 0 else self._comm[a][2 * pair_index + 1]
            qb = self._comm[b][pair_index] if i == len(hops) - 1 else self._comm[b][2 * pair_index]
            qc.reset(qa)
            qc.reset(qb)
            qc.h(qa)
            qc.cx(qa, qb)  # link entanglement source (modelling boundary, see module docstring)
            right_of[a] = qa
            left_of[b] = qb
            self._epr += 1
        end_q = left_of[route_nodes[-1]]
        for m in route_nodes[1:-1]:  # entanglement swapping
            c1, c2 = left_of[m], right_of[m]
            qc.cx(c1, c2)
            qc.h(c1)
            qc.measure(c1, aux[0])
            qc.measure(c2, aux[1])
            with qc.if_test((aux[1], 1)):
                qc.x(end_q)
            with qc.if_test((aux[0], 1)):
                qc.z(end_q)
        return right_of[route_nodes[0]], end_q

    def _remote_cx(self, ctrl: Qubit, tgt: Qubit, route_nodes: tuple[int, ...], pair_index: int = 0,
                   gate: str = "cx") -> None:
        qc, aux = self._qc, self._aux
        ea, eb = self._epr_pair(route_nodes, pair_index)
        qc.cx(ctrl, ea)                 # cat-entangler (source QPU)
        qc.measure(ea, aux[0])
        with qc.if_test((aux[0], 1)):
            qc.x(eb)                    # destination QPU now holds a copy of the control's Z-basis value
        if gate == "cz":
            qc.cz(eb, tgt)
        else:
            qc.cx(eb, tgt)
        qc.h(eb)                        # cat-disentangler
        qc.measure(eb, aux[1])
        with qc.if_test((aux[1], 1)):
            qc.z(ctrl)
        qc.reset(ea)
        qc.reset(eb)

    def _teleport(self, src: Qubit, route_nodes: tuple[int, ...], pair_index: int) -> Qubit:
        """Teleport the state of ``src`` to the destination end of a fresh EPR pair; returns that qubit."""
        qc, aux = self._qc, self._aux
        ea, eb = self._epr_pair(route_nodes, pair_index)
        qc.cx(src, ea)
        qc.h(src)
        qc.measure(src, aux[0])
        qc.measure(ea, aux[1])
        with qc.if_test((aux[1], 1)):
            qc.x(eb)
        with qc.if_test((aux[0], 1)):
            qc.z(eb)
        qc.reset(ea)
        qc.reset(src)
        return eb

    def _remote(self, s: ScheduledOperation) -> None:
        a, b = (self._slots[p] for p in s.physical_qubits)
        self._remote_dispatch(s.gate_type, a, b, s.route.nodes)  # route runs from QPU(a) to QPU(b)

    def _remote_dispatch(self, g: str, a: Qubit, b: Qubit, nodes: tuple[int, ...]) -> None:
        """Distributed gadget for remote gate ``g`` on data qubits ``a`` (QPU nodes[0]) and ``b`` (nodes[-1])."""
        if g in ("cx", "cz"):
            self._remote_cx(a, b, nodes, 0, g)
        elif g == "ecr":
            for name, idx, params in self._ecr:
                qs = [(a, b)[i] for i in idx]
                if name == "cx":
                    if qs[0] is a:
                        self._remote_cx(a, b, nodes, 0)
                    else:
                        self._remote_cx(b, a, tuple(reversed(nodes)), 0)
                else:
                    self._qc.append(make_gate("u", params), qs)
        elif g == "swap":
            eb = self._teleport(a, nodes, 0)                      # a's state -> comm qubit on QPU(b)
            ea = self._teleport(b, tuple(reversed(nodes)), 1)     # b's state -> comm qubit on QPU(a)
            self._qc.swap(ea, a)
            self._qc.swap(eb, b)
            self._qc.reset(ea)
            self._qc.reset(eb)
            self._swaps += 2
        else:
            raise ValidationError(f"remote gate {g} is not supported by the routed-circuit builder")

    def _move(self, s: ScheduledOperation) -> None:
        old, new = (self._slots[p] for p in s.physical_qubits)
        self._remote_dispatch_move(old, new, s.route.nodes)

    def _remote_dispatch_move(self, old: Qubit, new: Qubit, nodes: tuple[int, ...]) -> None:
        """Teleport the state of ``old`` (QPU nodes[0]) into the free slot ``new`` (QPU nodes[-1])."""
        eb = self._teleport(old, nodes, 0)
        self._qc.swap(eb, new)
        self._qc.reset(eb)
        self._swaps += 1

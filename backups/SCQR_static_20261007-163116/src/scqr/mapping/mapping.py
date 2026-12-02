"""Explicit ``logical qubit -> physical qubit -> QPU`` mapping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from scqr.errors import MappingError
from scqr.hardware.topology import NetworkTopology, PhysicalQubit


@dataclass(frozen=True)
class MappingChange:
    """A recorded change of a logical qubit's physical location."""

    logical_qubit: int
    from_physical: str
    to_physical: str
    from_qpu: int
    to_qpu: int
    time: float
    reason: str
    operation_id: int | None = None  # the MOVE operation that realises the change

    def to_dict(self) -> dict:
        return dict(vars(self))


class QubitMapping:
    """Bijective map between logical qubits and occupied physical qubits.

    The QPU of a logical qubit is always derived from its physical qubit, so the
    three identities can never disagree.
    """

    def __init__(self, topology: NetworkTopology, placement: Mapping[int, PhysicalQubit]) -> None:
        self.topology = topology
        self._l2p: dict[int, PhysicalQubit] = {}
        self._p2l: dict[PhysicalQubit, int] = {}
        self.changes: list[MappingChange] = []
        for l, p in sorted(placement.items()):
            self._place(int(l), p)

    def _place(self, logical: int, phys: PhysicalQubit) -> None:
        qpu = self.topology.qpus.get(phys.qpu_id)
        if qpu is None:
            raise MappingError(f"physical qubit {phys} is on unknown QPU{phys.qpu_id}")
        if not 0 <= phys.index < qpu.qubit_capacity:
            raise MappingError(f"physical qubit {phys} does not exist (QPU capacity {qpu.qubit_capacity})")
        if phys in self._p2l:
            raise MappingError(f"physical qubit {phys} already holds logical q{self._p2l[phys]}")
        if logical in self._l2p:
            raise MappingError(f"logical q{logical} is already mapped")
        self._l2p[logical] = phys
        self._p2l[phys] = logical

    # ------------------------------------------------------------ factories
    @classmethod
    def from_partition(cls, topology: NetworkTopology, partition: Mapping[int, int]) -> "QubitMapping":
        """Assign each logical qubit the lowest free physical qubit of its QPU."""
        next_free: dict[int, int] = {}
        placement: dict[int, PhysicalQubit] = {}
        for l in sorted(partition):
            qpu = int(partition[l])
            idx = next_free.get(qpu, 0)
            placement[l] = PhysicalQubit(qpu, idx)
            next_free[qpu] = idx + 1
        return cls(topology, placement)

    def copy(self) -> "QubitMapping":
        m = QubitMapping(self.topology, dict(self._l2p))
        m.changes = list(self.changes)
        return m

    # -------------------------------------------------------------- queries
    def physical_of(self, logical: int) -> PhysicalQubit:
        try:
            return self._l2p[logical]
        except KeyError as exc:
            raise MappingError(f"logical q{logical} is not mapped") from exc

    def qpu_of(self, logical: int) -> int:
        return self.physical_of(logical).qpu_id

    def logical_at(self, phys: PhysicalQubit) -> int | None:
        return self._p2l.get(phys)

    def logical_qubits(self) -> list[int]:
        return sorted(self._l2p)

    def logical_on(self, qpu: int) -> list[int]:
        return sorted(l for l, p in self._l2p.items() if p.qpu_id == qpu)

    def available_qubits(self, qpu: int) -> list[PhysicalQubit]:
        return [p for p in self.topology.qpus[qpu].physical_qubits if p not in self._p2l]

    def partition(self) -> dict[int, int]:
        return {l: p.qpu_id for l, p in sorted(self._l2p.items())}

    # -------------------------------------------------------------- updates
    def move(self, logical: int, target_qpu: int, time: float, reason: str,
             operation_id: int | None = None, target: PhysicalQubit | None = None) -> MappingChange:
        free = self.available_qubits(target_qpu)
        if not free:
            raise MappingError(f"QPU{target_qpu} has no free physical qubit for q{logical}")
        old = self.physical_of(logical)
        if old.qpu_id == target_qpu:
            raise MappingError(f"q{logical} is already on QPU{target_qpu}")
        if target is not None and target not in free:
            raise MappingError(f"physical qubit {target} is not a free qubit of QPU{target_qpu}")
        new = target if target is not None else free[0]
        del self._p2l[old]
        del self._l2p[logical]
        self._place(logical, new)
        change = MappingChange(logical, old.id, new.id, old.qpu_id, target_qpu, time, reason, operation_id)
        self.changes.append(change)
        return change

    def validate(self, num_logical: int | None = None) -> None:
        if num_logical is not None and sorted(self._l2p) != list(range(num_logical)):
            raise MappingError(f"mapping covers {sorted(self._l2p)}, expected 0..{num_logical - 1}")
        if len(set(self._l2p.values())) != len(self._l2p):
            raise MappingError("two logical qubits share a physical qubit")

    def to_dict(self) -> dict:
        return {str(l): {"physical": p.id, "qpu": p.qpu_id} for l, p in sorted(self._l2p.items())}

    def describe(self) -> str:
        return ", ".join(f"q{l}->{p.id}" for l, p in sorted(self._l2p.items()))

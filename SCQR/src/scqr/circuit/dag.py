"""Operation dependency DAG.

Edges encode true execution dependencies:

* **qubit order** - consecutive operations on the same logical qubit;
* **clbit order** - writes to the same classical bit stay ordered;
* **classical conditions** (dynamic circuits) - a conditional operation depends
  on the last measurement writing any clbit its condition reads, and a later
  write to that clbit waits for every conditional reader;
* **barriers** - a barrier depends on the last operation of every qubit it
  spans, and later operations on those qubits depend on the barrier.

Layers are ASAP dependency layers; operations in the same layer are mutually
independent and *may* run concurrently, subject to the resource scheduler.
"""

from __future__ import annotations

from typing import Iterable, Iterator

import networkx as nx

from scqr.circuit.operations import Dependency, Operation, OperationStatus
from scqr.resources.durations import DurationModel


class OperationDAG:
    """Dependency DAG over :class:`Operation` objects (nodes are operation ids)."""

    def __init__(self, operations: list[Operation], durations: DurationModel) -> None:
        self.operations: dict[int, Operation] = {op.operation_id: op for op in operations}
        if len(self.operations) != len(operations):
            raise ValueError("operation ids must be unique")
        self.graph = nx.DiGraph()
        self._build(operations, durations)

    # ----------------------------------------------------------------- build
    def _build(self, operations: list[Operation], durations: DurationModel) -> None:
        g = self.graph
        last_on_qubit: dict[int, int] = {}
        last_writer: dict[int, int] = {}                 # clbit -> last operation writing it
        readers_since_write: dict[int, list[int]] = {}   # clbit -> conditional readers since that write
        for op in operations:
            g.add_node(op.operation_id)
            deps: dict[int, list[str]] = {}
            for q in op.logical_qubits:
                if q in last_on_qubit:
                    deps.setdefault(last_on_qubit[q], []).append(f"qubit q{q}")
            for c in op.clbits:  # write after write / write after read
                if c in last_writer:
                    deps.setdefault(last_writer[c], []).append(f"clbit c{c}")
                for r in readers_since_write.get(c, []):
                    if r != op.operation_id:
                        deps.setdefault(r, []).append(f"clbit c{c} (read by condition)")
            for c in op.condition_clbits:  # read after write: the condition needs the measured value
                if c in last_writer:
                    deps.setdefault(last_writer[c], []).append(f"condition on c{c}")
            op.dependencies = [Dependency(p, ", ".join(r)) for p, r in sorted(deps.items())]
            for pred in deps:
                g.add_edge(pred, op.operation_id)
            for q in op.logical_qubits:
                last_on_qubit[q] = op.operation_id
            for c in op.condition_clbits:
                readers_since_write.setdefault(c, []).append(op.operation_id)
            for c in op.clbits:
                last_writer[c] = op.operation_id
                readers_since_write[c] = []

        for op in operations:
            op.predecessors = tuple(sorted(g.predecessors(op.operation_id)))
            op.successors = tuple(sorted(g.successors(op.operation_id)))

        # ASAP layers and nominal earliest start (local durations, a lower bound before routing)
        for oid in nx.topological_sort(g):
            op = self.operations[oid]
            op.duration = durations.local_duration(op)
            if op.predecessors:
                preds = [self.operations[p] for p in op.predecessors]
                op.layer = 1 + max(p.layer for p in preds)  # type: ignore[operator]
                op.earliest_start = max(p.earliest_start + p.duration for p in preds)  # type: ignore[operator]
            else:
                op.layer = 0
                op.earliest_start = 0.0
            op.status = OperationStatus.ANALYZED

        # bottom level: longest nominal path from the start of an operation to the end of the circuit.
        # Used as list-scheduling priority (larger = more critical).
        self.bottom_level: dict[int, float] = {}
        for oid in reversed(list(nx.topological_sort(g))):
            op = self.operations[oid]
            tail = max((self.bottom_level[s] for s in op.successors), default=0.0)
            self.bottom_level[oid] = op.duration + tail  # type: ignore[operator]

    # --------------------------------------------------------------- queries
    def __len__(self) -> int:
        return len(self.operations)

    def __iter__(self) -> Iterator[Operation]:
        return iter(self.operations.values())

    def topological_order(self) -> list[int]:
        """Deterministic topological order (ties broken by operation id)."""
        return list(nx.lexicographical_topological_sort(self.graph))

    def layers(self) -> list[list[int]]:
        out: dict[int, list[int]] = {}
        for op in self.operations.values():
            out.setdefault(op.layer, []).append(op.operation_id)  # type: ignore[arg-type]
        return [sorted(out[k]) for k in sorted(out)]

    @property
    def depth(self) -> int:
        return len(self.layers())

    def nominal_critical_path(self) -> float:
        return max((op.earliest_start + op.duration for op in self.operations.values()), default=0.0)  # type: ignore[operator]

    def descendants(self, op_id: int) -> set[int]:
        return nx.descendants(self.graph, op_id)

    def operations_on_qubit(self, qubit: int) -> list[Operation]:
        return [op for op in self.operations.values() if qubit in op.logical_qubits]

    def parallel_groups(self) -> list[list[int]]:
        """Alias of :meth:`layers`: groups of mutually independent operations."""
        return self.layers()

    def verify_order(self, order: Iterable[int]) -> bool:
        """True if ``order`` is a topological order of this DAG."""
        pos = {oid: i for i, oid in enumerate(order)}
        return all(pos[u] < pos[v] for u, v in self.graph.edges)

    def to_dict(self) -> dict:
        return {"nodes": sorted(self.graph.nodes), "edges": [list(e) for e in sorted(self.graph.edges)],
                "depth": self.depth}

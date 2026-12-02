"""Logical communication graph (derived analysis).

``node`` = logical qubit, ``edge`` = interaction between two logical qubits,
``weight`` = interaction intensity. The graph is derived from the operation
list and **never** replaces the operation DAG: each edge keeps the ids of the
distinct operations that contribute to it.
"""

from __future__ import annotations

from typing import Callable, Mapping

import networkx as nx

from scqr.circuit.operations import Operation

# Default per-gate interaction weights: SWAP needs three CX-equivalent interactions.
DEFAULT_INTERACTION_WEIGHTS: dict[str, float] = {"cx": 1.0, "cz": 1.0, "ecr": 1.0, "swap": 3.0}


class LogicalCommunicationGraph:
    """Weighted interaction graph between logical qubits."""

    def __init__(self, operations: list[Operation], num_qubits: int,
                 weights: Mapping[str, float] | None = None) -> None:
        self.weights = dict(DEFAULT_INTERACTION_WEIGHTS if weights is None else weights)
        self.graph = nx.Graph()
        self.graph.add_nodes_from(range(num_qubits))
        for op in operations:
            if not op.requires_interaction:
                continue
            a, b = op.logical_qubits
            w = self.weights.get(op.gate_type, 1.0)
            if self.graph.has_edge(a, b):
                data = self.graph.edges[a, b]
                data["weight"] += w
                data["count"] += 1
                data["operations"].append(op.operation_id)
            else:
                self.graph.add_edge(a, b, weight=w, count=1, operations=[op.operation_id])

    def weight(self, a: int, b: int) -> float:
        return self.graph.edges[a, b]["weight"] if self.graph.has_edge(a, b) else 0.0

    def operations_between(self, a: int, b: int) -> list[int]:
        return list(self.graph.edges[a, b]["operations"]) if self.graph.has_edge(a, b) else []

    def interaction_strength(self, qubit: int) -> float:
        return float(self.graph.degree(qubit, weight="weight"))

    def strongly_interacting_pairs(self, top_k: int | None = None) -> list[tuple[int, int, float]]:
        pairs = sorted(((a, b, d["weight"]) for a, b, d in self.graph.edges(data=True)),
                       key=lambda t: (-t[2], t[0], t[1]))
        return pairs if top_k is None else pairs[:top_k]

    @property
    def total_weight(self) -> float:
        return float(sum(d["weight"] for _, _, d in self.graph.edges(data=True)))

    def cut_cost(self, assignment: Mapping[int, int],
                 distance: Callable[[int, int], float] | None = None) -> float:
        """Communication cost of a qubit->QPU assignment.

        ``sum_{(a,b)} weight(a,b) * distance(qpu(a), qpu(b))`` where the default
        distance is 1 for different QPUs and 0 for the same QPU.
        """
        total = 0.0
        for a, b, d in self.graph.edges(data=True):
            pa, pb = assignment[a], assignment[b]
            if pa == pb:
                continue
            total += d["weight"] * (distance(pa, pb) if distance else 1.0)
        return total

    def to_dict(self) -> dict:
        return {
            "nodes": sorted(self.graph.nodes),
            "edges": [{"a": a, "b": b, "weight": d["weight"], "count": d["count"], "operations": d["operations"]}
                      for a, b, d in sorted(self.graph.edges(data=True))],
        }

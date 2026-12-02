"""Initial logical-qubit partitioning across QPUs.

All partitioners respect per-QPU data-qubit capacity and are deterministic for a
given random generator. The communication-aware partitioner minimises

    cost(P) = sum_{(a,b) in E} w(a,b) * d(P(a), P(b))

where ``E``/``w`` come from the logical communication graph and ``d`` is the
hop distance between QPUs (or 1 for any remote pair when topology-awareness is
off). It runs a greedy affinity placement followed by Kernighan-Lin style
move/swap refinement.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Mapping

import numpy as np

from scqr.circuit.comm_graph import LogicalCommunicationGraph
from scqr.config import PartitioningConfig
from scqr.errors import PartitioningError
from scqr.hardware.topology import NetworkTopology

PARTITION_STREAM = "partition"


def _check_capacity(num_qubits: int, topology: NetworkTopology) -> None:
    if num_qubits > topology.total_qubit_capacity:
        raise PartitioningError(f"{num_qubits} logical qubits exceed total QPU capacity "
                                f"{topology.total_qubit_capacity}")


def _check_assignment(assignment: Mapping[int, int], num_qubits: int, topology: NetworkTopology) -> None:
    if sorted(assignment) != list(range(num_qubits)):
        raise PartitioningError(f"assignment must cover logical qubits 0..{num_qubits - 1}")
    load: dict[int, int] = {}
    for l, q in assignment.items():
        if q not in topology.qpus:
            raise PartitioningError(f"q{l} assigned to unknown QPU{q}")
        load[q] = load.get(q, 0) + 1
    for q, n in load.items():
        if n > topology.qpus[q].qubit_capacity:
            raise PartitioningError(f"QPU{q} assigned {n} qubits but has capacity {topology.qpus[q].qubit_capacity}")


class Partitioner(ABC):
    name = "abstract"

    @abstractmethod
    def _assign(self, num_qubits: int, graph: LogicalCommunicationGraph, topology: NetworkTopology,
                rng: np.random.Generator) -> dict[int, int]:
        ...

    def partition(self, num_qubits: int, graph: LogicalCommunicationGraph, topology: NetworkTopology,
                  rng: np.random.Generator) -> dict[int, int]:
        _check_capacity(num_qubits, topology)
        assignment = self._assign(num_qubits, graph, topology, rng)
        _check_assignment(assignment, num_qubits, topology)
        return dict(sorted(assignment.items()))


class SequentialPartitioner(Partitioner):
    """Baseline: fill QPU0, then QPU1, ... in logical-qubit order."""

    name = "sequential"

    def _assign(self, num_qubits, graph, topology, rng):
        slots = [q for qid, qpu in sorted(topology.qpus.items()) for q in [qid] * qpu.qubit_capacity]
        return {l: slots[l] for l in range(num_qubits)}


class RoundRobinPartitioner(Partitioner):
    """Baseline: deal logical qubits to QPUs in turn (skipping full QPUs)."""

    name = "round_robin"

    def _assign(self, num_qubits, graph, topology, rng):
        ids = sorted(topology.qpus)
        load = {q: 0 for q in ids}
        out, i = {}, 0
        for l in range(num_qubits):
            while load[ids[i % len(ids)]] >= topology.qpus[ids[i % len(ids)]].qubit_capacity:
                i += 1
            q = ids[i % len(ids)]
            out[l] = q
            load[q] += 1
            i += 1
        return out


class RandomPartitioner(Partitioner):
    """Baseline: uniformly random capacity-respecting placement (seeded)."""

    name = "random"

    def _assign(self, num_qubits, graph, topology, rng):
        slots = [q for qid, qpu in sorted(topology.qpus.items()) for q in [qid] * qpu.qubit_capacity]
        perm = rng.permutation(len(slots))
        return {l: slots[int(perm[l])] for l in range(num_qubits)}


class ExplicitPartitioner(Partitioner):
    """Uses a user-supplied assignment (validated against capacity)."""

    name = "explicit"

    def __init__(self, assignment: Mapping[int, int]) -> None:
        self.assignment = {int(k): int(v) for k, v in assignment.items()}

    def _assign(self, num_qubits, graph, topology, rng):
        return dict(self.assignment)


class CommunicationAwarePartitioner(Partitioner):
    """Greedy affinity placement + KL-style refinement minimising weighted communication distance."""

    name = "communication_aware"

    def __init__(self, refinement_passes: int = 20, topology_aware: bool = True) -> None:
        self.refinement_passes = refinement_passes
        self.topology_aware = topology_aware

    def _distance_fn(self, topology: NetworkTopology) -> Callable[[int, int], float]:
        if self.topology_aware:
            return lambda a, b: 0.0 if a == b else topology.hop_distance(a, b)
        return lambda a, b: 0.0 if a == b else 1.0

    def _assign(self, num_qubits, graph, topology, rng):
        dist = self._distance_fn(topology)
        g = graph.graph
        cap = {q: qpu.qubit_capacity for q, qpu in topology.qpus.items()}
        load = {q: 0 for q in topology.qpus}
        assign: dict[int, int] = {}

        # seeded tie-breaking keeps the method deterministic but not biased to low indices
        tiebreak = {l: float(v) for l, v in zip(range(num_qubits), rng.random(num_qubits))}
        order = sorted(range(num_qubits), key=lambda l: (-graph.interaction_strength(l), tiebreak[l]))

        for l in order:
            best_q, best_key = None, None
            for q in sorted(topology.qpus):
                if load[q] >= cap[q]:
                    continue
                cost = sum(d["weight"] * dist(q, assign[n]) for n, d in g[l].items() if n in assign)
                affinity = sum(d["weight"] for n, d in g[l].items() if assign.get(n) == q)
                # lower cost first; then higher affinity; then most free capacity; then id
                key = (cost, -affinity, -(cap[q] - load[q]), q)
                if best_key is None or key < best_key:
                    best_q, best_key = q, key
            assign[l] = best_q  # type: ignore[assignment]
            load[best_q] += 1  # type: ignore[index]

        self._refine(assign, graph, topology, dist, cap, load)
        return assign

    @staticmethod
    def _qubit_cost(l: int, q: int, assign: dict[int, int], g, dist, exclude: int | None = None) -> float:
        return sum(d["weight"] * dist(q, assign[n]) for n, d in g[l].items() if n != exclude)

    def _refine(self, assign, graph, topology, dist, cap, load) -> None:
        g = graph.graph
        qubits = sorted(assign)
        qpus = sorted(topology.qpus)
        for _ in range(self.refinement_passes):
            improved = False
            for a in qubits:
                qa = assign[a]
                cur_a = self._qubit_cost(a, qa, assign, g, dist)
                # (1) move to a QPU with free capacity
                best_gain, best_target = 1e-12, None
                for q in qpus:
                    if q == qa or load[q] >= cap[q]:
                        continue
                    gain = cur_a - self._qubit_cost(a, q, assign, g, dist)
                    if gain > best_gain:
                        best_gain, best_target = gain, q
                if best_target is not None:
                    load[qa] -= 1
                    load[best_target] += 1
                    assign[a] = best_target
                    improved = True
                    continue
                # (2) swap with a qubit on another QPU
                best_gain, best_b = 1e-12, None
                for b in qubits:
                    qb = assign[b]
                    if qb == qa:
                        continue
                    before = cur_a + self._qubit_cost(b, qb, assign, g, dist, exclude=a)
                    w_ab = g[a][b]["weight"] if g.has_edge(a, b) else 0.0
                    after = (self._qubit_cost(a, qb, assign, g, dist, exclude=b) + w_ab * dist(qb, qa)
                             + self._qubit_cost(b, qa, assign, g, dist, exclude=a))
                    gain = before - after
                    if gain > best_gain:
                        best_gain, best_b = gain, b
                if best_b is not None:
                    assign[a], assign[best_b] = assign[best_b], assign[a]
                    improved = True
            if not improved:
                break


def make_partitioner(cfg: PartitioningConfig) -> Partitioner:
    if cfg.method == "communication_aware":
        return CommunicationAwarePartitioner(cfg.refinement_passes, cfg.topology_aware)
    if cfg.method == "sequential":
        return SequentialPartitioner()
    if cfg.method == "round_robin":
        return RoundRobinPartitioner()
    if cfg.method == "random":
        return RandomPartitioner()
    if cfg.method == "explicit":
        return ExplicitPartitioner(cfg.assignment)
    raise PartitioningError(f"unknown partitioning method {cfg.method}")  # pragma: no cover

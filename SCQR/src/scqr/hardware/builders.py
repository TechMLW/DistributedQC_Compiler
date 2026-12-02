"""Topology construction: programmatic presets, files, explicit config and seeded random graphs."""

from __future__ import annotations

import math

import numpy as np

from scqr.config import NetworkConfig, QPUConfig, ValueRange
from scqr.errors import TopologyError
from scqr.hardware.topology import QPU, Link, NetworkTopology
from scqr.seeding import SeedManager

TOPOLOGY_STREAM = "topology"


def _sample(rng: np.random.Generator, r: ValueRange, integer: bool = False) -> float:
    if r.is_fixed:
        return int(r.min) if integer else r.min
    if integer:
        return int(rng.integers(int(math.ceil(r.min)), int(math.floor(r.max)) + 1))
    return float(rng.uniform(r.min, r.max))


def _make_qpus(qcfg: QPUConfig) -> list[QPU]:
    return [QPU(i, qcfg.qubits_per_qpu, qcfg.communication_qubits, qcfg.local_gate_capacity)
            for i in range(qcfg.count)]


def _edges_for(kind: str, n: int, ncfg: NetworkConfig, rng: np.random.Generator) -> list[tuple[int, int]]:
    if n == 1:
        return []
    if kind == "line":
        return [(i, i + 1) for i in range(n - 1)]
    if kind == "ring":
        return [(i, (i + 1) % n) for i in range(n)] if n > 2 else [(0, 1)]
    if kind == "star":
        return [(0, i) for i in range(1, n)]
    if kind == "full":
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    if kind == "grid":
        cols = ncfg.grid_columns or int(math.ceil(math.sqrt(n)))
        edges = []
        for i in range(n):
            r, c = divmod(i, cols)
            if c + 1 < cols and i + 1 < n:
                edges.append((i, i + 1))
            if i + cols < n:
                edges.append((i, i + cols))
        return edges
    if kind == "random":
        # random spanning tree (guarantees connectivity) + extra edges with probability `density`
        order = list(rng.permutation(n))
        edges = set()
        for k in range(1, n):
            parent = order[int(rng.integers(0, k))]
            edges.add(tuple(sorted((int(order[k]), int(parent)))))
        for i in range(n):
            for j in range(i + 1, n):
                if (i, j) not in edges and rng.random() < ncfg.density:
                    edges.add((i, j))
        return sorted(edges)
    raise TopologyError(f"unknown generated topology kind '{kind}'")


def generate_topology(kind: str, qpus: list[QPU], ncfg: NetworkConfig, rng: np.random.Generator) -> NetworkTopology:
    """Generate a preset/random topology; link properties are drawn from the configured ranges."""
    edges = _edges_for(kind, len(qpus), ncfg, rng)
    links = [Link(a, b, capacity=int(_sample(rng, ncfg.link_capacity, integer=True)),
                  latency=float(_sample(rng, ncfg.latency)),
                  fidelity=float(_sample(rng, ncfg.fidelity)),
                  error_rate=float(_sample(rng, ncfg.error_rate)),
                  availability=ncfg.availability)
             for a, b in edges]
    return NetworkTopology(qpus, links)


def build_topology(qcfg: QPUConfig, ncfg: NetworkConfig, seeds: SeedManager) -> NetworkTopology:
    """Build the topology described by the configuration (deterministic given the master seed)."""
    defaults = {"qubits": qcfg.qubits_per_qpu, "communication_qubits": qcfg.communication_qubits,
                "local_gate_capacity": qcfg.local_gate_capacity}
    if ncfg.topology == "file":
        topo = NetworkTopology.from_file(ncfg.topology_file, defaults)  # type: ignore[arg-type]
    elif ncfg.topology == "explicit":
        topo = NetworkTopology.from_dict({"qpus": ncfg.qpus, "links": ncfg.links}, defaults)
    else:
        topo = generate_topology(ncfg.topology, _make_qpus(qcfg), ncfg, seeds.generator(TOPOLOGY_STREAM))
    topo.validate(require_connected=True)
    return topo

"""Distributed QPU and network topology model.

Identities are kept separate:

* a :class:`PhysicalQubit` is a hardware data-qubit slot on one QPU;
* a :class:`QPU` owns physical data qubits, communication qubits (used only for
  entanglement distribution) and a local-gate resource;
* a :class:`Link` is a *resource* (an entanglement-generation channel between
  two QPUs), never an operation.

Links are undirected: one link's capacity is shared by both directions.
Mutable runtime state (reservations / occupancy) is not stored here; it lives in
:class:`scqr.resources.ledger.ReservationLedger` and is joined on demand.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import networkx as nx
import yaml

from scqr.errors import TopologyError


@dataclass(frozen=True, order=True)
class PhysicalQubit:
    qpu_id: int
    index: int

    @property
    def id(self) -> str:
        return f"QPU{self.qpu_id}:p{self.index}"

    def __str__(self) -> str:
        return self.id


@dataclass
class QPU:
    qpu_id: int
    qubit_capacity: int
    communication_qubits: int = 2
    local_gate_capacity: int | None = None

    def __post_init__(self) -> None:
        if self.qubit_capacity < 0:
            raise TopologyError(f"QPU{self.qpu_id}: qubit_capacity must be >= 0")
        if self.communication_qubits < 0:
            raise TopologyError(f"QPU{self.qpu_id}: communication_qubits must be >= 0")
        if self.local_gate_capacity is None:
            self.local_gate_capacity = max(1, self.qubit_capacity)
        if self.local_gate_capacity < 1:
            raise TopologyError(f"QPU{self.qpu_id}: local_gate_capacity must be >= 1")

    @property
    def physical_qubits(self) -> list[PhysicalQubit]:
        return [PhysicalQubit(self.qpu_id, i) for i in range(self.qubit_capacity)]

    @property
    def communication_resources(self) -> int:
        return self.communication_qubits

    @property
    def local_gate_resources(self) -> int:
        return int(self.local_gate_capacity)  # type: ignore[arg-type]

    @property
    def name(self) -> str:
        return f"QPU{self.qpu_id}"

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.qpu_id, "qubits": self.qubit_capacity,
                "communication_qubits": self.communication_qubits,
                "local_gate_capacity": self.local_gate_capacity}


@dataclass(frozen=True)
class CapacityWindow:
    """Overrides a link's capacity in ``[start, end)`` (e.g. a maintenance outage)."""

    start: float
    end: float
    capacity: int


@dataclass
class Link:
    source_qpu: int
    destination_qpu: int
    capacity: int
    latency: float
    fidelity: float = 1.0
    error_rate: float = 0.0
    availability: float = 1.0
    available: bool = True
    capacity_windows: list[CapacityWindow] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.source_qpu == self.destination_qpu:
            raise TopologyError(f"self-loop link on QPU{self.source_qpu}")
        a, b = sorted((int(self.source_qpu), int(self.destination_qpu)))
        self.source_qpu, self.destination_qpu = a, b
        if self.capacity < 0:
            raise TopologyError(f"link {self.link_id}: capacity must be >= 0")
        if self.latency < 0:
            raise TopologyError(f"link {self.link_id}: latency must be >= 0")
        if not 0.25 <= self.fidelity <= 1.0:
            raise TopologyError(f"link {self.link_id}: fidelity must lie in [0.25, 1]")
        if not 0.0 <= self.error_rate <= 1.0:
            raise TopologyError(f"link {self.link_id}: error_rate must lie in [0, 1]")
        if not 0.0 <= self.availability <= 1.0:
            raise TopologyError(f"link {self.link_id}: availability must lie in [0, 1]")
        self.capacity_windows = [w if isinstance(w, CapacityWindow) else CapacityWindow(**w)
                                 for w in self.capacity_windows]

    @property
    def link_id(self) -> str:
        return f"{self.source_qpu}-{self.destination_qpu}"

    @property
    def endpoints(self) -> tuple[int, int]:
        return self.source_qpu, self.destination_qpu

    @property
    def effective_capacity(self) -> int:
        """Base capacity C(r) available for reservations (``floor(capacity * availability)``)."""
        if not self.available:
            return 0
        return int(math.floor(self.capacity * self.availability + 1e-9))

    @property
    def delivered_fidelity(self) -> float:
        """Fidelity of one delivered EPR pair (Werner source + depolarizing channel)."""
        w = (4.0 * self.fidelity - 1.0) / 3.0
        w *= (1.0 - self.error_rate)
        return 0.25 + 0.75 * w

    def to_dict(self) -> dict[str, Any]:
        out = {"source": self.source_qpu, "target": self.destination_qpu, "capacity": self.capacity,
               "latency": self.latency, "fidelity": self.fidelity, "error_rate": self.error_rate,
               "availability": self.availability, "available": self.available}
        if self.capacity_windows:
            out["capacity_windows"] = [vars(w) for w in self.capacity_windows]
        return out


def link_key(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


class NetworkTopology:
    """QPUs plus inter-QPU links, backed by a NetworkX graph."""

    def __init__(self, qpus: Iterable[QPU], links: Iterable[Link]) -> None:
        self.qpus: dict[int, QPU] = {}
        for q in qpus:
            if q.qpu_id in self.qpus:
                raise TopologyError(f"duplicate QPU id {q.qpu_id}")
            self.qpus[q.qpu_id] = q
        self.links: dict[tuple[int, int], Link] = {}
        for l in links:
            key = link_key(l.source_qpu, l.destination_qpu)
            if key in self.links:
                raise TopologyError(f"duplicate link {l.link_id}")
            for end in key:
                if end not in self.qpus:
                    raise TopologyError(f"link {l.link_id} references unknown QPU{end}")
            self.links[key] = l
        self.version = 0
        self._rebuild_graph()

    # ------------------------------------------------------------- structure
    def _rebuild_graph(self) -> None:
        g = nx.Graph()
        g.add_nodes_from(sorted(self.qpus))
        for key, l in sorted(self.links.items()):
            if l.effective_capacity > 0:
                g.add_edge(*key, link=l, latency=l.latency,
                           fidelity_cost=-math.log(max(l.delivered_fidelity, 1e-12)))
        self.graph = g
        self._hop_cache: dict[int, dict[int, int]] | None = None
        self._latency_cache: dict[int, dict[int, float]] | None = None
        self.version += 1

    def set_link_available(self, a: int, b: int, available: bool) -> None:
        self.link(a, b).available = available
        self._rebuild_graph()

    def link(self, a: int, b: int) -> Link:
        try:
            return self.links[link_key(a, b)]
        except KeyError as exc:
            raise TopologyError(f"no link between QPU{a} and QPU{b}") from exc

    def has_link(self, a: int, b: int) -> bool:
        return link_key(a, b) in self.links

    def neighbors(self, qpu: int) -> list[int]:
        return sorted(self.graph.neighbors(qpu))

    @property
    def num_qpus(self) -> int:
        return len(self.qpus)

    @property
    def total_qubit_capacity(self) -> int:
        return sum(q.qubit_capacity for q in self.qpus.values())

    def is_connected(self) -> bool:
        return self.num_qpus <= 1 or nx.is_connected(self.graph)

    def hop_distance(self, a: int, b: int) -> float:
        if self._hop_cache is None:
            self._hop_cache = {s: d for s, d in nx.all_pairs_shortest_path_length(self.graph)}
        return float(self._hop_cache.get(a, {}).get(b, math.inf))

    def latency_distance(self, a: int, b: int) -> float:
        """Minimum total link latency between two QPUs (classical message delay)."""
        if self._latency_cache is None:
            self._latency_cache = dict(nx.all_pairs_dijkstra_path_length(self.graph, weight="latency"))
        return float(self._latency_cache.get(a, {}).get(b, math.inf))

    def density(self) -> float:
        n = self.num_qpus
        return 0.0 if n < 2 else 2 * self.graph.number_of_edges() / (n * (n - 1))

    def validate(self, require_connected: bool = True) -> None:
        if not self.qpus:
            raise TopologyError("topology has no QPUs")
        if require_connected and not self.is_connected():
            comps = [sorted(c) for c in nx.connected_components(self.graph)]
            raise TopologyError(f"topology is disconnected (usable links only): components {comps}")

    # ---------------------------------------------------------- serialization
    def to_dict(self) -> dict[str, Any]:
        return {"qpus": [q.to_dict() for _, q in sorted(self.qpus.items())],
                "links": [l.to_dict() for _, l in sorted(self.links.items())]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], defaults: Mapping[str, Any] | None = None) -> "NetworkTopology":
        """Build from the topology file schema (see ``docs/CONFIGURATION.md``)."""
        defaults = dict(defaults or {})
        defaults.update(data.get("defaults", {}) or {})
        links_in = data.get("links") or []
        qpus_in = data.get("qpus") or []
        qpu_defaults = {"qubits": defaults.get("qubits", 4),
                        "communication_qubits": defaults.get("communication_qubits", 2),
                        "local_gate_capacity": defaults.get("local_gate_capacity")}
        qpus: dict[int, QPU] = {}
        for entry in qpus_in:
            e = {**qpu_defaults, **entry}
            unknown = set(e) - {"id", "qubits", "communication_qubits", "local_gate_capacity"}
            if unknown:
                raise TopologyError(f"QPU entry has unknown keys {sorted(unknown)}")
            qpus[int(e["id"])] = QPU(int(e["id"]), int(e["qubits"]), int(e["communication_qubits"]),
                                     e["local_gate_capacity"])
        link_defaults = {k: defaults[k] for k in ("capacity", "latency", "fidelity", "error_rate", "availability")
                         if k in defaults}
        links: list[Link] = []
        allowed = {"source", "target", "capacity", "latency", "fidelity", "error_rate", "availability",
                   "available", "capacity_windows"}
        for entry in links_in:
            if isinstance(entry, (list, tuple)):
                entry = {"source": entry[0], "target": entry[1], **(entry[2] if len(entry) > 2 else {})}
            e = {**link_defaults, **entry}
            unknown = set(e) - allowed
            if unknown:
                raise TopologyError(f"link entry has unknown keys {sorted(unknown)}")
            for req in ("source", "target", "capacity", "latency"):
                if req not in e:
                    raise TopologyError(f"link entry {entry} is missing '{req}'")
            for end in (int(e["source"]), int(e["target"])):
                if end not in qpus:
                    qpus[end] = QPU(end, int(qpu_defaults["qubits"]), int(qpu_defaults["communication_qubits"]),
                                    qpu_defaults["local_gate_capacity"])
            links.append(Link(int(e["source"]), int(e["target"]), int(e["capacity"]), float(e["latency"]),
                              float(e.get("fidelity", 1.0)), float(e.get("error_rate", 0.0)),
                              float(e.get("availability", 1.0)), bool(e.get("available", True)),
                              list(e.get("capacity_windows", []))))
        return cls(qpus.values(), links)

    @classmethod
    def from_file(cls, path: str | Path, defaults: Mapping[str, Any] | None = None) -> "NetworkTopology":
        from scqr.paths import not_found_message, resolve
        found = resolve(path)
        if found is None:
            raise TopologyError(not_found_message("topology file", path))
        path = found
        text = path.read_text(encoding="utf-8")
        data = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
        if not isinstance(data, Mapping):
            raise TopologyError(f"{path}: topology file must contain a mapping")
        # allow a full SCQR config whose network section holds the topology
        if "network" in data and "links" not in data:
            data = data["network"]
        return cls.from_dict(data, defaults)

    def describe(self) -> str:
        lines = [f"Topology: {self.num_qpus} QPUs, {len(self.links)} links, density={self.density():.2f}, "
                 f"connected={self.is_connected()}"]
        for _, q in sorted(self.qpus.items()):
            lines.append(f"  {q.name}: data_qubits={q.qubit_capacity} comm_qubits={q.communication_qubits} "
                         f"local_gate_capacity={q.local_gate_capacity} neighbors={self.neighbors(q.qpu_id)}")
        for _, l in sorted(self.links.items()):
            lines.append(f"  link {l.link_id}: capacity={l.capacity} (effective {l.effective_capacity}) "
                         f"latency={l.latency:g} fidelity={l.fidelity:.4f} error_rate={l.error_rate:.4f} "
                         f"delivered_fidelity={l.delivered_fidelity:.4f}")
        return "\n".join(lines)

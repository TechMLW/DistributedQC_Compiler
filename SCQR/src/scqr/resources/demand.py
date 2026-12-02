"""Resource-demand model.

Resources (identified by string ids):

``link:A-B``  entanglement-generation channels of the link between QPU A and B.
              Capacity = number of EPR pairs the link can generate concurrently.
``comm:Q``    communication qubits of QPU Q (memory slots that hold EPR halves).
``gate:Q``    concurrent local-gate slots of QPU Q (data-qubit gates).

A remote two-qubit gate between QPUs ``A`` and ``B`` executed over route
``A = n0 -> n1 -> ... -> nk = B`` is modelled as gate teleportation
(cat-entangler / cat-disentangler) consuming ``p`` end-to-end EPR pairs
(``timing.epr_pairs[gate]``). Its timing (all values configurable):

* ``t_epr  = max_i (epr_generation + latency(n_i, n_{i+1}))`` - hops generate in parallel;
* ``t_swap = entanglement_swap + latency(n1 .. nk) + classical_processing`` if ``k > 1``, else 0;
* ``t_gate`` - local operations of the teleportation protocol plus two
  classical messages over the route (``2 * L``, ``L = latency(route)``).

Demand records (one :class:`ResourceDemand` per operation x resource):

* every hop link: ``p`` units during ``[s, s + epr_generation + latency_hop)``
  (or the whole operation if ``timing.link_occupancy == "operation"``);
* endpoint communication qubits: ``p`` units during the whole operation;
* intermediate communication qubits: ``2p`` units during ``[s, s + t_epr + entanglement_swap)``;
* local operations: 1 unit of ``gate:Q`` during the operation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from scqr.config import TimingConfig
from scqr.hardware.topology import NetworkTopology
from scqr.routing.routes import Route

ResourceId = str


def link_resource(a: int, b: int) -> ResourceId:
    a, b = (a, b) if a < b else (b, a)
    return f"link:{a}-{b}"


def comm_resource(qpu: int) -> ResourceId:
    return f"comm:{qpu}"


def gate_resource(qpu: int) -> ResourceId:
    return f"gate:{qpu}"


def resource_kind(resource: ResourceId) -> str:
    return resource.split(":", 1)[0]


def parse_link_resource(resource: ResourceId) -> tuple[int, int]:
    a, b = resource.split(":", 1)[1].split("-")
    return int(a), int(b)


@dataclass(frozen=True)
class ResourceDemand:
    """Demand of one operation on one resource over a half-open interval ``[start, end)``."""

    operation_id: int
    resource_id: ResourceId
    start_time: float
    end_time: float
    demand: float
    role: str = ""

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time

    def shifted(self, delta: float) -> "ResourceDemand":
        return ResourceDemand(self.operation_id, self.resource_id, self.start_time + delta,
                              self.end_time + delta, self.demand, self.role)

    def to_dict(self) -> dict:
        return {"operation_id": self.operation_id, "resource_id": self.resource_id,
                "start_time": self.start_time, "end_time": self.end_time, "duration": self.duration,
                "demand": self.demand, "role": self.role}


@dataclass(frozen=True)
class RemoteTiming:
    epr: float
    swap: float
    gate: float
    classical_latency: float
    epr_pairs: int
    hop_generation: tuple[float, ...] = field(default=())

    @property
    def total(self) -> float:
        return self.epr + self.swap + self.gate

    def to_dict(self) -> dict:
        return {"t_epr": self.epr, "t_swap": self.swap, "t_gate": self.gate, "total": self.total,
                "classical_latency": self.classical_latency, "epr_pairs": self.epr_pairs}


class DemandModel:
    """Computes timing and per-resource demand of remote, move and local operations."""

    def __init__(self, topology: NetworkTopology, timing: TimingConfig, dynamics=None) -> None:
        self.topology = topology
        self.timing = timing
        self.dynamics = dynamics  # optional NetworkDynamics: latencies in force at the operation start

    def latency(self, a: int, b: int, t: float = 0.0) -> float:
        if self.dynamics is not None:
            return self.dynamics.latency_at(a, b, t)
        return self.topology.link(a, b).latency

    # ------------------------------------------------------------ timing
    def epr_pairs(self, gate_type: str) -> int:
        return int(self.timing.epr_pairs.get(gate_type, 1))

    def _protocol_time(self, gate_type: str, latency: float) -> float:
        t = self.timing
        if gate_type == "move":
            # teleportation: Bell measurement at source, classical message, Pauli corrections,
            # then a local SWAP of the received state into a free data qubit (3 two-qubit gates)
            return (t.two_qubit_gate + t.single_qubit_gate + t.measurement + latency + t.classical_processing
                    + 2 * t.single_qubit_gate + 3 * t.two_qubit_gate)
        if gate_type == "swap":
            # two parallel teleportations followed by local SWAPs back into the data qubits
            return (t.two_qubit_gate + t.single_qubit_gate + t.measurement + latency + t.classical_processing
                    + 2 * t.single_qubit_gate + 3 * t.two_qubit_gate)
        # CX / CZ / ECR by gate teleportation (cat-entangler + cat-disentangler)
        return (t.two_qubit_gate + t.measurement + latency + t.classical_processing + t.single_qubit_gate
                + t.two_qubit_gate + t.single_qubit_gate + t.measurement + latency + t.classical_processing
                + t.single_qubit_gate)

    def _duration(self, route: Route, gate_type: str, lat: list[float]) -> float:
        t = self.timing
        swap = (t.entanglement_swap + sum(lat[1:]) + t.classical_processing) if route.hops > 1 else 0.0
        return t.epr_generation + max(lat) + swap + self._protocol_time(gate_type, sum(lat))

    def remote_timing(self, route: Route, gate_type: str, start: float = 0.0) -> RemoteTiming:
        if route.hops < 1:
            raise ValueError("remote timing requires a route with at least one hop")
        t = self.timing
        lat = [self.latency(a, b, start) for a, b in route.links]
        if self.dynamics is not None:
            # conservative under time-varying latency: use the largest latency in force during the
            # operation; iterate because the duration itself depends on the latencies
            for _ in range(8):
                horizon = start + self._duration(route, gate_type, lat)
                new = [self.dynamics.max_latency(a, b, start, horizon) for a, b in route.links]
                if new == lat:
                    break
                lat = new
        hop_gen = tuple(t.epr_generation + x for x in lat)
        t_epr = max(hop_gen)
        if route.hops > 1:
            tail_latency = sum(lat[1:])
            t_swap = t.entanglement_swap + tail_latency + t.classical_processing
        else:
            t_swap = 0.0
        total_latency = sum(lat)
        return RemoteTiming(t_epr, t_swap, self._protocol_time(gate_type, total_latency), total_latency,
                            self.epr_pairs(gate_type), hop_gen)

    # ------------------------------------------------------------ demands
    def remote_demands(self, op_id: int, gate_type: str, route: Route, start: float
                       ) -> tuple[list[ResourceDemand], RemoteTiming]:
        timing = self.remote_timing(route, gate_type, start)
        p = timing.epr_pairs
        end = start + timing.total
        out: list[ResourceDemand] = []
        for (a, b), gen in zip(route.links, timing.hop_generation):
            link_end = end if self.timing.link_occupancy == "operation" else start + gen
            out.append(ResourceDemand(op_id, link_resource(a, b), start, link_end, p,
                                      f"EPR generation on link {a}-{b}"))
        for q in (route.source, route.destination):
            out.append(ResourceDemand(op_id, comm_resource(q), start, end, p, f"endpoint comm qubit(s) on QPU{q}"))
        swap_end = start + timing.epr + self.timing.entanglement_swap
        for q in route.intermediates:
            out.append(ResourceDemand(op_id, comm_resource(q), start, swap_end, 2 * p,
                                      f"entanglement swapping on QPU{q}"))
        return out, timing

    def local_demands(self, op_id: int, qpu: int, start: float, duration: float) -> list[ResourceDemand]:
        if duration <= 0:
            return []
        return [ResourceDemand(op_id, gate_resource(qpu), start, start + duration, 1, f"local gate on QPU{qpu}")]

    # ------------------------------------------------------------ capacities
    def base_capacity(self, resource: ResourceId) -> int:
        kind = resource_kind(resource)
        if kind == "link":
            return self.topology.link(*parse_link_resource(resource)).effective_capacity
        qpu = self.topology.qpus[int(resource.split(":", 1)[1])]
        if kind == "comm":
            return qpu.communication_qubits
        if kind == "gate":
            return qpu.local_gate_resources
        raise ValueError(f"unknown resource {resource}")

    def all_resources(self) -> list[ResourceId]:
        res = [link_resource(a, b) for a, b in sorted(self.topology.links)]
        for q in sorted(self.topology.qpus):
            res += [comm_resource(q), gate_resource(q)]
        return res

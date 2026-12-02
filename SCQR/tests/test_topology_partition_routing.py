import json

import pytest

from scqr.circuit.comm_graph import LogicalCommunicationGraph
from scqr.circuit.parser import CircuitParser
from scqr.config import NetworkConfig, QPUConfig, RoutingConfig, PartitioningConfig
from scqr.errors import MappingError, PartitioningError, TopologyError
from scqr.hardware.builders import build_topology
from scqr.hardware.topology import Link, NetworkTopology, PhysicalQubit, QPU
from scqr.mapping.mapping import QubitMapping
from scqr.mapping.partition import (
    CommunicationAwarePartitioner, ExplicitPartitioner, RandomPartitioner, RoundRobinPartitioner,
    SequentialPartitioner, make_partitioner,
)
from scqr.routing.routes import RouteGenerator
from scqr.seeding import SeedManager


def square_with_diagonal():
    qpus = [QPU(i, 2, 2) for i in range(4)]
    links = [Link(0, 1, 4, 5), Link(1, 2, 4, 5), Link(2, 3, 4, 5), Link(3, 0, 4, 5), Link(0, 2, 2, 8)]
    return NetworkTopology(qpus, links)


# ------------------------------------------------------------------ topology
def test_programmatic_topology_properties():
    t = square_with_diagonal()
    assert t.num_qpus == 4 and len(t.links) == 5
    assert t.link(2, 0).link_id == "0-2"  # undirected, canonical id
    assert t.hop_distance(1, 3) == 2
    assert t.qpus[0].physical_qubits == [PhysicalQubit(0, 0), PhysicalQubit(0, 1)]
    with pytest.raises(TopologyError):
        Link(1, 1, 1, 1)
    with pytest.raises(TopologyError):
        NetworkTopology([QPU(0, 1)], [Link(0, 9, 1, 1)])


def test_unavailable_link_is_removed_from_routing_graph():
    t = square_with_diagonal()
    v = t.version
    t.set_link_available(0, 2, False)
    assert not t.graph.has_edge(0, 2) and t.version > v
    assert t.link(0, 2).effective_capacity == 0


def test_availability_scales_capacity_and_delivered_fidelity():
    l = Link(0, 1, capacity=10, latency=1, fidelity=0.9, error_rate=0.1, availability=0.55)
    assert l.effective_capacity == 5
    w = (4 * 0.9 - 1) / 3 * 0.9
    assert l.delivered_fidelity == pytest.approx(0.25 + 0.75 * w)


def test_random_topology_is_seeded_and_connected():
    q, n = QPUConfig(count=8), NetworkConfig(topology="random", density=0.3)
    t1 = build_topology(q, n, SeedManager(5))
    t2 = build_topology(q, n, SeedManager(5))
    t3 = build_topology(q, n, SeedManager(6))
    assert t1.to_dict() == t2.to_dict()
    assert t1.to_dict() != t3.to_dict()
    assert t1.is_connected()
    for l in t1.links.values():
        assert 4 <= l.capacity <= 12 and 5 <= l.latency <= 30


@pytest.mark.parametrize("kind,edges", [("line", 5), ("ring", 6), ("star", 5), ("full", 15), ("grid", 7)])
def test_preset_topologies(kind, edges):
    t = build_topology(QPUConfig(count=6), NetworkConfig(topology=kind, link_capacity=3), SeedManager(1))
    assert len(t.links) == edges and t.is_connected()


def test_topology_file_yaml_and_json(tmp_path):
    data = {"defaults": {"qubits": 3, "communication_qubits": 1},
            "qpus": [{"id": 0, "qubits": 5}],
            "links": [{"source": 0, "target": 1, "capacity": 2, "latency": 4},
                      [1, 2, {"capacity": 1, "latency": 7, "fidelity": 0.99}]]}
    jp = tmp_path / "t.json"
    jp.write_text(json.dumps(data))
    t = NetworkTopology.from_file(jp)
    assert t.qpus[0].qubit_capacity == 5 and t.qpus[2].qubit_capacity == 3
    assert t.link(1, 2).fidelity == 0.99
    yp = tmp_path / "t.yaml"
    import yaml
    yp.write_text(yaml.safe_dump(t.to_dict()))
    assert NetworkTopology.from_file(yp).to_dict() == t.to_dict()
    with pytest.raises(TopologyError):
        NetworkTopology.from_dict({"links": [{"source": 0, "target": 1, "capacity": 1, "latency": 1, "bogus": 1}]})


def test_disconnected_topology_rejected():
    ncfg = NetworkConfig(topology="explicit", links=[{"source": 0, "target": 1, "capacity": 1, "latency": 1},
                                                     {"source": 2, "target": 3, "capacity": 1, "latency": 1}])
    with pytest.raises(TopologyError, match="disconnected"):
        build_topology(QPUConfig(count=4), ncfg, SeedManager(0))


# -------------------------------------------------------------- partitioning
def _graph(pairs, n):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(n)
    for a, b in pairs:
        qc.cx(a, b)
    return LogicalCommunicationGraph(CircuitParser().parse(qc).operations, n)


def test_communication_aware_colocates_strong_pairs():
    t = square_with_diagonal()
    g = _graph([(0, 4)] * 5 + [(1, 5)] * 5 + [(2, 6)] * 5 + [(3, 7)] * 5 + [(0, 1)], 8)
    rng = SeedManager(1).generator("partition")
    p = CommunicationAwarePartitioner().partition(8, g, t, rng)
    assert p[0] == p[4] and p[1] == p[5] and p[2] == p[6] and p[3] == p[7]
    seq = SequentialPartitioner().partition(8, g, t, rng)
    assert g.cut_cost(p) < g.cut_cost(seq)


def test_partitioners_respect_capacity_and_are_deterministic():
    t = square_with_diagonal()
    g = _graph([(i, (i + 3) % 8) for i in range(8)], 8)
    for part in (SequentialPartitioner(), RoundRobinPartitioner(), RandomPartitioner(),
                 CommunicationAwarePartitioner()):
        a = part.partition(8, g, t, SeedManager(3).generator("partition"))
        b = part.partition(8, g, t, SeedManager(3).generator("partition"))
        assert a == b
        loads = {q: list(a.values()).count(q) for q in range(4)}
        assert all(v <= 2 for v in loads.values())
    with pytest.raises(PartitioningError):
        SequentialPartitioner().partition(9, _graph([], 9), t, SeedManager(0).generator("p"))
    with pytest.raises(PartitioningError):
        ExplicitPartitioner({i: 0 for i in range(8)}).partition(8, g, t, SeedManager(0).generator("p"))


def test_make_partitioner():
    assert make_partitioner(PartitioningConfig(method="round_robin")).name == "round_robin"
    assert make_partitioner(PartitioningConfig(method="explicit", assignment={0: 1})).name == "explicit"


# ------------------------------------------------------------------- mapping
def test_mapping_identities_and_moves():
    t = square_with_diagonal()
    m = QubitMapping.from_partition(t, {0: 0, 1: 0, 2: 1, 3: 2})
    assert m.physical_of(1) == PhysicalQubit(0, 1) and m.qpu_of(3) == 2
    assert m.logical_at(PhysicalQubit(1, 0)) == 2
    assert m.available_qubits(1) == [PhysicalQubit(1, 1)]
    ch = m.move(3, 1, time=10.0, reason="test")
    assert m.qpu_of(3) == 1 and ch.from_qpu == 2 and ch.to_physical == "QPU1:p1"
    assert m.changes == [ch]
    with pytest.raises(MappingError):
        m.move(0, 1, 0.0, "full")  # QPU1 is now full
    with pytest.raises(MappingError):
        QubitMapping(t, {0: PhysicalQubit(0, 0), 1: PhysicalQubit(0, 0)})
    with pytest.raises(MappingError):
        QubitMapping(t, {0: PhysicalQubit(0, 7)})


# ------------------------------------------------------------------- routing
def test_shortest_latency_and_k_shortest_routes():
    t = square_with_diagonal()
    gen = RouteGenerator(t, RoutingConfig(k_paths=3))
    assert gen.shortest(0, 2, "hops").nodes == (0, 2)
    assert gen.shortest(0, 2, "latency").nodes == (0, 2)  # 8 < 10
    ks = gen.k_shortest(0, 2, 3, "hops")
    assert [r.nodes for r in ks][0] == (0, 2) and {r.nodes for r in ks[1:]} == {(0, 1, 2), (0, 3, 2)}
    r = ks[1]
    assert r.hops == 2 and r.latency == 10 and r.intermediates == (r.nodes[1],)
    assert str(gen.shortest(0, 2)) == "QPU0 -> QPU2"


def test_route_cache_and_avoidance():
    t = square_with_diagonal()
    gen = RouteGenerator(t, RoutingConfig(k_paths=3))
    gen.candidates(0, 2)
    misses = gen.cache_misses
    gen.candidates(0, 2)
    assert gen.cache_misses == misses and gen.cache_hits > 0
    alt = gen.avoiding(0, 2, excluded_links=[(0, 2)])
    assert alt is not None and alt.hops == 2 and (0, 2) not in alt.links
    assert gen.avoiding(0, 2, excluded_links=[(0, 2), (0, 1), (0, 3)]) is None
    t.set_link_available(0, 2, False)  # topology change invalidates cache keys
    assert gen.shortest(0, 2).hops == 2


def test_route_fidelity_composes_werner_parameters():
    t = NetworkTopology([QPU(0, 1), QPU(1, 1), QPU(2, 1)],
                        [Link(0, 1, 1, 1, fidelity=0.9), Link(1, 2, 1, 1, fidelity=0.9)])
    r = RouteGenerator(t, RoutingConfig()).shortest(0, 2)
    w = (4 * 0.9 - 1) / 3
    assert r.fidelity == pytest.approx(0.25 + 0.75 * w * w)

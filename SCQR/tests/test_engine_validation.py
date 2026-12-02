"""End-to-end engine runs, quantum-correctness validation, reproducibility and serialization."""

import json

import numpy as np
import pytest
from qiskit import QuantumCircuit

from scqr import SCQREngine
from scqr.backends.qiskit_routed import RoutedCircuitBuilder
from scqr.circuit.operations import OperationStatus
from scqr.errors import ConfigurationError
from scqr.experiments.workloads import build_workload
from scqr.validation.qiskit_validation import QiskitValidator

FULLY_CONNECTED = {
    "qpus": {"count": 3, "qubits_per_qpu": 3, "communication_qubits": 2},
    "network": {"topology": "full", "link_capacity": 2, "latency": 5},  # remote SWAP needs 2 EPR pairs
    "validation": {"qiskit_shots": 2048},
}
LINE = {
    "qpus": {"count": 3, "qubits_per_qpu": 2, "communication_qubits": 2},
    "network": {"topology": "line", "link_capacity": 2, "latency": 4},
    "partitioning": {"method": "round_robin"},
    "validation": {"qiskit_shots": 2048},
}


def _engine(base, mode="qiskit_simulation", **over):
    data = {**base, "simulation": {"seed": 5, "mode": mode}}
    return SCQREngine.from_config(data, overrides=over or None)


@pytest.mark.parametrize("name,params", [
    ("bell", {}),
    ("ghz", {"num_qubits": 6}),
    ("teleportation", {}),
    ("adder", {"bits": 2, "a": 3, "b": 1}),
    ("variational", {"num_qubits": 6, "layers": 1}),
    ("random", {"num_qubits": 6, "num_gates": 25, "two_qubit_gates": ("cx", "cz", "swap", "ecr")}),
])
def test_routed_circuit_preserves_computation(name, params):
    qc = build_workload(name, np.random.default_rng(3), **params)
    r = _engine(FULLY_CONNECTED, partitioning={"method": "round_robin"}).run(qc)
    v = r.quantum_results["validation"]
    assert v["performed"] and v["passed"], v
    assert r.metrics["remote_operations"] > 0 or name == "bell"


def test_multi_hop_entanglement_swapping_preserves_computation():
    qc = QuantumCircuit(6)
    qc.h(0); qc.cx(0, 2); qc.cx(0, 4); qc.ry(0.4, 4); qc.cz(4, 1); qc.swap(1, 5); qc.ecr(5, 0)
    qc.measure_all()
    r = _engine(LINE).run(qc)
    hops = [s.route.hops for s in r.scheduled_operations if s.route is not None]
    assert max(hops) == 2                         # QPU0 <-> QPU2 goes through QPU1
    assert r.quantum_results["validation"]["passed"]


def test_unmeasured_and_midcircuit_measurement_circuits():
    qc = QuantumCircuit(4)
    qc.h(0); qc.cx(0, 3); qc.ry(1.1, 1); qc.cz(1, 3)
    r = _engine(LINE).run(qc)
    assert r.quantum_results["validation"]["passed"]
    qc2 = QuantumCircuit(4, 2)
    qc2.h(0); qc2.cx(0, 3); qc2.measure(3, 0); qc2.reset(3); qc2.x(3); qc2.cx(3, 1); qc2.measure(1, 1)
    r2 = _engine(LINE).run(qc2)
    v = r2.quantum_results["validation"]
    assert v["method"].startswith("sampled") and v["passed"]


def test_validation_detects_a_broken_routed_circuit():
    qc = build_workload("ghz", num_qubits=6)
    r = _engine(LINE).run(qc)
    routed = RoutedCircuitBuilder(r.topology, SCQREngine().config.timing).build(r.final_execution_plan,
                                                                               _parsed(qc))
    # corrupt the distributed program: flip one data qubit right before measurement
    routed.circuit.data.insert(len(routed.circuit.data) - 6,
                               routed.circuit.data[0].replace(operation=_x(), qubits=(routed.data_slots["QPU1:p0"],),
                                                              clbits=()))
    report = QiskitValidator(2048, 0.06, 24, seed=1).validate(_parsed(qc).normalized, routed)
    assert report.performed and not report.passed


def _parsed(qc):
    from scqr.circuit.parser import CircuitParser
    return CircuitParser().parse(qc)


def _x():
    from qiskit.circuit.library import XGate
    return XGate()


def test_routing_only_and_schedule_modes():
    qc = build_workload("ghz", num_qubits=6)
    r0 = _engine(LINE, mode="routing_only").run(qc)
    assert r0.final_execution_plan is None and r0.routes and r0.scheduled_operations == []
    r1 = _engine(LINE, mode="routing_plus_schedule").run(qc)
    assert r1.final_execution_plan is not None and r1.routed_circuit is None
    assert all(o.status in (OperationStatus.SCHEDULED, OperationStatus.DEFERRED) for o in r1.operations)


def test_explicit_operation_list_through_engine():
    ops = [{"gate": "h", "qubits": [0]}, {"gate": "cx", "qubits": [0, 5]}, {"gate": "ry", "qubits": [5], "params": [0.4]},
           {"gate": "cx", "qubits": [5, 3]}, {"gate": "measure", "qubits": [3], "clbits": [0]}]
    r = _engine(LINE).run(ops)
    assert [o.label for o in r.operations] == ["H(q0)", "CX(q0,q5)", "RY(0.4)(q5)", "CX(q5,q3)", "Measure(q3)"]
    assert r.quantum_results["validation"]["passed"]


def test_compare_uses_identical_inputs_for_every_policy():
    qc = build_workload("communication_pairs", np.random.default_rng(1), num_qubits=8, num_pairs=12)
    res = _engine(FULLY_CONNECTED, mode="routing_plus_schedule").compare(qc)
    assert set(res) == {"static", "global", "scqr"}
    first = res["static"]
    for r in res.values():
        assert r.topology is first.topology
        assert r.initial_mapping == first.initial_mapping and r.seed == first.seed
        assert [o.label for o in r.operations] == [o.label for o in first.operations]
        assert r.metrics["capacity_violations"] == 0
    with pytest.raises(ConfigurationError):
        _engine(LINE).run(qc, policy="nonsense")


def test_reproducible_with_same_seed():
    qc = build_workload("communication_pairs", np.random.default_rng(1), num_qubits=8, num_pairs=12)
    cfg = {"simulation": {"seed": 99, "mode": "routing_plus_schedule"},
           "qpus": {"count": 4, "qubits_per_qpu": 3}, "network": {"topology": "random"}}
    a = SCQREngine.from_config(cfg).run(qc)
    b = SCQREngine.from_config(cfg).run(qc)
    c = SCQREngine.from_config({**cfg, "simulation": {"seed": 100, "mode": "routing_plus_schedule"}}).run(qc)
    strip = lambda m: {k: v for k, v in m.items() if not k.startswith("time_")}
    assert strip(a.metrics) == strip(b.metrics)
    assert a.topology.to_dict() == b.topology.to_dict()
    assert [s.to_dict() for s in a.scheduled_operations] == [s.to_dict() for s in b.scheduled_operations]
    assert a.topology.to_dict() != c.topology.to_dict()
    assert a.seed_streams == b.seed_streams and "topology" in a.seed_streams


def test_result_serialization(tmp_path):
    from scqr.demos import congestion_circuit, congestion_config
    r = SCQREngine(congestion_config("qiskit_simulation")).run(congestion_circuit())
    files = r.save(tmp_path)
    data = json.loads(files["result"].read_text())
    for key in ("original_circuit", "operations", "operation_dag", "logical_communication_graph", "topology",
                "initial_partition", "initial_mapping", "execution_windows", "scheduled_operations", "routes",
                "resource_reservations", "congestion_events", "rerouting_events", "deferred_operations",
                "repartition_events", "final_mapping", "final_execution_plan", "network_statistics",
                "quantum_results", "metrics"):
        assert key in data or key == "original_circuit"
    assert data["rerouting_events"][0]["explanation"].startswith("Operation")
    assert json.loads(files["metrics"].read_text())["capacity_violations"] == 0
    assert files["schedule"].read_text().count("\n") == len(r.scheduled_operations) + 1
    assert "routed_qasm" in files and "OPENQASM 3" in files["routed_qasm"].read_text()
    assert "link:0-2" in r.explain() and "selectively rerouted" in r.explain()

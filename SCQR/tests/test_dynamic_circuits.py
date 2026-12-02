"""Dynamic circuits: mid-circuit measurement + classical feed-forward through the whole pipeline."""

import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit_aer import AerSimulator

from scqr import SCQREngine
from scqr.circuit.dag import OperationDAG
from scqr.circuit.parser import CircuitParser
from scqr.config import TimingConfig
from scqr.errors import UnsupportedOperationError
from scqr.experiments.workloads import build_workload
from scqr.resources.durations import DurationModel
from scqr.validation.qiskit_validation import _normalize, _tvd

LINE3 = {
    "simulation": {"seed": 4, "mode": "qiskit_simulation"},
    "qpus": {"count": 3, "qubits_per_qpu": 3, "communication_qubits": 2},
    "network": {"topology": "line", "link_capacity": 2, "latency": 7},
    "partitioning": {"method": "round_robin"},
    "validation": {"qiskit_shots": 2048},
}


def _mixed_control_flow():
    q, c = QuantumRegister(3), ClassicalRegister(2, "c")
    qc = QuantumCircuit(q, c)
    qc.h(0)
    qc.measure(0, c[0])
    with qc.if_test((c[0], 1)) as else_:
        qc.x(1)
        qc.cx(1, 2)
    with else_:
        qc.h(2)
    with qc.switch(c) as case:
        with case(0):
            qc.x(0)
        with case(1, 2):
            qc.ry(0.4, 0)
        with case(case.DEFAULT):
            qc.z(0)
    with qc.for_loop(range(2)):
        qc.sx(2)
    qc.measure(2, c[1])
    return qc


def test_flattening_preserves_operations_and_conditions():
    p = CircuitParser().parse(_mixed_control_flow())
    labels = [o.label for o in p.operations]
    assert labels[2:5] == ["if[c0] X(q1)", "if[c0] CX(q1,q2)", "if[!(c0)] H(q2)"]
    assert labels[5].startswith("if[(c == 0)]") and "||" in labels[6] and labels[7].startswith("if[!(")
    assert [o.gate_type for o in p.operations[8:10]] == ["sx", "sx"]     # for-loop unrolled
    assert p.is_dynamic and len(p.conditions) == 5
    assert p.operations[2].condition_id == p.operations[3].condition_id  # one branch, one condition
    assert all(o.source_index == 2 for o in p.operations[2:5])


def test_normalized_circuit_is_equivalent_to_original():
    qc = _mixed_control_flow()
    p = CircuitParser().parse(qc)
    a = _normalize(AerSimulator(seed_simulator=1).run(qc, shots=8000).result().get_counts())
    b = _normalize(AerSimulator(seed_simulator=2).run(p.normalized, shots=8000).result().get_counts())
    assert _tvd(a, b) < 0.04


def test_classical_dependencies_in_dag():
    p = CircuitParser().parse(_mixed_control_flow())
    dag = OperationDAG(p.operations, DurationModel(TimingConfig()))
    ops = dag.operations
    assert 1 in ops[2].predecessors                       # X(q1) waits for Measure(q0)->c0
    assert "condition on c0" in ops[2].dependencies[0].reason
    final_measure = ops[len(ops) - 1]                     # Measure(q2)->c1 must follow every reader of c1
    assert {5, 6, 7} <= dag.descendants(0) and any(r in final_measure.predecessors for r in (5, 6, 7))


def test_rejections():
    qc = QuantumCircuit(2, 1)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.measure(1, 0)                                   # writes its own condition bit
    with pytest.raises(UnsupportedOperationError, match="own condition"):
        CircuitParser().parse(qc)


@pytest.mark.parametrize("name", ["dynamic_teleportation", "dynamic_ghz"])
def test_dynamic_workloads_route_and_validate(name):
    qc = build_workload(name)
    r = SCQREngine.from_config(LINE3).run(qc)
    v = r.quantum_results["validation"]
    assert v["passed"], v
    cond_remote = [s for s in r.scheduled_operations if s.condition_id is not None]
    assert cond_remote and r.metrics["capacity_violations"] == 0
    if name == "dynamic_teleportation":
        assert set(v["routed_distribution"]) <= {"000", "001", "010", "011"}   # 'out' bit always 0


def test_mixed_control_flow_routes_and_validates():
    r = SCQREngine.from_config(LINE3).run(_mixed_control_flow())
    assert r.quantum_results["validation"]["passed"]
    n_if = sum(ci.operation.name == "if_else" for ci in r.routed_circuit.data)
    n_cond = sum(s.condition_id is not None for s in r.scheduled_operations)
    assert n_if >= n_cond > 0   # every conditional operation is wrapped (protocols add their own if_else)


def test_conditional_remote_gate_and_classical_latency():
    q, m = QuantumRegister(4), ClassicalRegister(1, "m")
    qc = QuantumCircuit(q, m, ClassicalRegister(2, "o"))
    qc.h(0)
    qc.measure(0, m[0])                       # measured on QPU0
    with qc.if_test((m[0], 1)):
        qc.cx(2, 3)                           # q2 on QPU2, q3 on QPU0 (round robin) -> conditional remote gate
    qc.measure(2, 1)
    qc.measure(3, 2)
    cfg = {**LINE3, "partitioning": {"method": "explicit", "assignment": {0: 0, 1: 1, 2: 2, 3: 0}}}
    r = SCQREngine.from_config(cfg).run(qc)
    s = {x.operation_id: x for x in r.scheduled_operations}
    meas, cx = s[1], s[2]
    assert cx.kind.value == "remote" and cx.condition_text == "c0"
    # condition bit travels QPU0 -> QPU2 over two 7-unit links before the remote gate may start
    assert cx.start >= meas.end + 14 - 1e-9
    assert r.quantum_results["validation"]["passed"]


def test_dynamic_circuit_network_simulation():
    from scqr.backends import available_network_backends
    if not available_network_backends()["sequence"]:
        pytest.skip("SeQUeNCe not installed")
    r = SCQREngine.from_config({**LINE3, "simulation": {"seed": 4, "mode": "full"}}).run(
        build_workload("dynamic_teleportation"))
    n = r.network_statistics
    assert n["operations_unfinished"] == [] and n["occupancy_violations"] == [] and n["late_operations"] == 0
    assert r.quantum_results["validation"]["passed"]

import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter

from scqr.circuit.comm_graph import LogicalCommunicationGraph
from scqr.circuit.dag import OperationDAG
from scqr.circuit.operations import OperationKind, OperationStatus
from scqr.circuit.parser import CircuitParser, circuit_from_operations
from scqr.config import TimingConfig
from scqr.errors import CircuitParseError, UnsupportedOperationError
from scqr.resources.durations import DurationModel


def _parse(qc):
    return CircuitParser().parse(qc)


def test_parses_actual_gates_with_parameters():
    qc = QuantumCircuit(8)
    qc.h(0); qc.h(1); qc.cx(0, 5); qc.ry(0.4, 5); qc.cx(5, 7); qc.cx(2, 6)
    qc.measure_all()
    p = _parse(qc)
    labels = [op.label for op in p.operations]
    assert labels[:6] == ["H(q0)", "H(q1)", "CX(q0,q5)", "RY(0.4)(q5)", "CX(q5,q7)", "CX(q2,q6)"]
    assert p.operations[3].parameters == (0.4,)
    assert labels[6] == "Barrier(q0,q1,q2,q3,q4,q5,q6,q7)"
    assert sum(op.kind is OperationKind.MEASUREMENT for op in p.operations) == 8
    assert [op.source_index for op in p.operations] == list(range(len(qc.data)))


def test_full_supported_gate_set():
    qc = QuantumCircuit(3, 1)
    for g in ("id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "sxdg"):
        getattr(qc, g)(0)
    qc.rx(0.1, 0); qc.ry(0.2, 1); qc.rz(0.3, 2); qc.u(0.1, 0.2, 0.3, 0)
    qc.cx(0, 1); qc.cz(1, 2); qc.swap(0, 2); qc.ecr(0, 1)
    qc.delay(50, 0, unit="ns"); qc.reset(1); qc.barrier(); qc.measure(0, 0)
    p = _parse(qc)
    assert p.decompositions == {}
    names = [op.gate_type for op in p.operations]
    assert names[-4:] == ["delay", "reset", "barrier", "measure"]
    assert p.operations[-4].parameters == (50.0,)


def test_repeated_interactions_remain_distinct_operations():
    qc = QuantumCircuit(6)
    qc.cx(0, 5); qc.cx(0, 5); qc.cx(0, 2)
    p = _parse(qc)
    assert [op.operation_id for op in p.operations] == [0, 1, 2]
    assert [op.label for op in p.operations] == ["CX(q0,q5)", "CX(q0,q5)", "CX(q0,q2)"]
    g = LogicalCommunicationGraph(p.operations, 6)
    assert g.weight(0, 5) == 2 and g.weight(0, 2) == 1
    assert g.operations_between(0, 5) == [0, 1]  # aggregation keeps operation identities


def test_unsupported_gate_is_decomposed_with_provenance():
    qc = QuantumCircuit(3)
    qc.h(0); qc.ccx(0, 1, 2); qc.x(2)
    p = _parse(qc)
    assert p.decompositions == {1: "ccx"}
    dec = [op for op in p.operations if op.decomposed_from == "ccx"]
    assert len(dec) > 3 and all(op.source_index == 1 for op in dec)
    assert p.operations[0].label == "H(q0)" and p.operations[-1].label == "X(q2)"
    assert all(op.gate_type in ("cx", "h", "t", "tdg") for op in dec)


def test_decomposition_preserves_unitary():
    from qiskit.quantum_info import Operator
    qc = QuantumCircuit(3)
    qc.h(0); qc.ccx(0, 1, 2); qc.cswap(2, 0, 1)
    p = _parse(qc)
    assert Operator(p.normalized).equiv(Operator(qc))


def test_rejects_unbound_parameters_and_control_flow():
    qc = QuantumCircuit(1)
    qc.rx(Parameter("theta"), 0)
    with pytest.raises(CircuitParseError, match="unbound"):
        _parse(qc)
    qc2 = QuantumCircuit(2, 1)
    qc2.measure(0, 0)
    with qc2.while_loop((qc2.clbits[0], 1)):
        qc2.x(1)
        qc2.measure(1, 0)
    with pytest.raises(UnsupportedOperationError, match="data-dependent iteration"):
        _parse(qc2)


def test_explicit_operation_list_input():
    ops = [{"gate": "h", "qubits": [0]}, ("cnot", [0, 5]), {"gate": "ry", "qubits": [5], "params": [0.4]},
           {"gate": "measure", "qubits": [5]}]
    p = CircuitParser().parse(ops)
    assert [o.label for o in p.operations] == ["H(q0)", "CX(q0,q5)", "RY(0.4)(q5)", "Measure(q5)"]
    assert p.operations[3].clbits == (5,)
    assert p.num_qubits == 6
    with pytest.raises(UnsupportedOperationError):
        circuit_from_operations([("toffoli", [0, 1, 2])])
    with pytest.raises(CircuitParseError):
        circuit_from_operations([{"gate": "h"}])


def _dag(qc):
    p = _parse(qc)
    return p, OperationDAG(p.operations, DurationModel(TimingConfig()))


def test_dag_dependencies_layers_and_parallelism():
    qc = QuantumCircuit(4, 1)
    qc.h(0)          # 0
    qc.h(1)          # 1
    qc.cx(0, 1)      # 2
    qc.x(2)          # 3  independent
    qc.cx(1, 2)      # 4
    qc.measure(0, 0)  # 5
    qc.measure(2, 0)  # 6 same clbit -> ordered after 5
    p, dag = _dag(qc)
    ops = dag.operations
    assert ops[2].predecessors == (0, 1)
    assert ops[4].predecessors == (2, 3)
    assert ops[6].predecessors == (4, 5)
    assert "clbit c0" in [d.reason for d in ops[6].dependencies][-1]
    assert dag.layers()[0] == [0, 1, 3]
    assert ops[2].layer == 1 and ops[4].layer == 2
    assert ops[2].earliest_start == 1.0  # after H
    assert all(op.status is OperationStatus.ANALYZED for op in dag)
    assert dag.verify_order(dag.topological_order())
    assert ops[0].successors == (2,) and ops[2].successors == (4, 5)


def test_barrier_orders_across_qubits():
    qc = QuantumCircuit(3)
    qc.h(0); qc.barrier(0, 1); qc.x(1); qc.x(2)
    p, dag = _dag(qc)
    assert dag.operations[1].predecessors == (0,)
    assert dag.operations[2].predecessors == (1,)
    assert dag.operations[3].predecessors == ()
    assert dag.operations[1].duration == 0.0

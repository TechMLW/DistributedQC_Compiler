"""8-qubit GHZ state spread over 4 QPUs on a line (multi-hop routes + entanglement swapping)."""

from qiskit import QuantumCircuit


def build_circuit(n: int = 8) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    qc.measure_all()
    return qc


if __name__ == "__main__":
    from scqr import SCQREngine

    engine = SCQREngine.from_config({
        "qpus": {"count": 4, "qubits_per_qpu": 2, "communication_qubits": 2},
        "network": {"topology": "line", "link_capacity": 2, "latency": 8},
        "partitioning": {"method": "round_robin"},  # deliberately communication-heavy placement
    })
    result = engine.run(build_circuit())
    print(result.summary())

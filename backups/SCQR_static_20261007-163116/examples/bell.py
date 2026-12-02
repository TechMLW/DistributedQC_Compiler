"""Bell pair across two QPUs (explicit partition forces the CX to be remote)."""

from qiskit import QuantumCircuit


def build_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure_all()
    return qc


if __name__ == "__main__":
    from scqr import SCQREngine

    engine = SCQREngine.from_config({
        "simulation": {"mode": "full"},
        "qpus": {"count": 2, "qubits_per_qpu": 1, "communication_qubits": 1},
        "network": {"topology": "line", "link_capacity": 1, "latency": 10},
    })
    result = engine.run(build_circuit())
    print(result.summary())
    print("routed circuit:\n", result.routed_circuit)

"""Quantum teleportation (deferred-measurement form, so the workload is a static circuit).

The ideal outcome is deterministic: the measured qubit is |0> with probability 1.
"""

from scqr.experiments.workloads import teleportation


def build_circuit():
    return teleportation(theta=0.7, phi=0.3)


if __name__ == "__main__":
    from scqr import SCQREngine

    engine = SCQREngine.from_config({
        "qpus": {"count": 3, "qubits_per_qpu": 1, "communication_qubits": 2},
        "network": {"topology": "line", "link_capacity": 2, "latency": 5},
    })
    result = engine.run(build_circuit())
    print(result.summary())
    print(result.quantum_results["validation"]["routed_distribution"])

"""Quantum arithmetic: Cuccaro ripple-carry adder computing 5 + 3 (Toffolis decomposed by the parser)."""

from scqr.experiments.workloads import ripple_adder


def build_circuit():
    return ripple_adder(bits=3, a=5, b=3)


if __name__ == "__main__":
    from scqr import SCQREngine

    engine = SCQREngine.from_config({
        "qpus": {"count": 3, "qubits_per_qpu": 3, "communication_qubits": 2},
        "network": {"topology": "ring", "link_capacity": 2, "latency": 6},
    })
    result = engine.run(build_circuit())
    print(result.summary())
    dist = result.quantum_results["validation"]["routed_distribution"]
    best = max(dist, key=dist.get)
    print(f"most likely output (cout b2 b1 b0) = {best} -> {int(best, 2)} (expected 8)")

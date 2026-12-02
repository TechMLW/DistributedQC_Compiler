"""Dynamic circuits: mid-circuit measurement + classical feed-forward across QPUs.

Real teleportation (measure, then classically corrected X / Z on another QPU) and a
constant-depth GHZ state prepared with parity measurements and ``if_test`` corrections.

    python examples/dynamic_circuit.py
    python -m scqr run --circuit examples/dynamic_circuit.py --mode full --explain
"""

from scqr.experiments.workloads import dynamic_ghz, dynamic_teleportation


def build_circuit():
    return dynamic_teleportation(theta=0.7, phi=0.3)


if __name__ == "__main__":
    from scqr import SCQREngine

    engine = SCQREngine.from_config({
        "simulation": {"mode": "full"},
        "qpus": {"count": 3, "qubits_per_qpu": 3, "communication_qubits": 2},
        "network": {"topology": "line", "link_capacity": 2, "latency": 7},
        "partitioning": {"method": "round_robin"},
    })
    for qc in (build_circuit(), dynamic_ghz(7)):
        r = engine.run(qc)
        print(f"== {qc.name}")
        for s in r.scheduled_operations:
            if s.condition_text:
                print(f"   conditional {s.label:<30} kind={s.kind.value:<6} start={s.start:g}")
        v = r.quantum_results["validation"]
        print(f"   Qiskit validation: passed={v['passed']} TVD={v['tvd']:.4f}  "
              f"network replay late ops={r.network_statistics['late_operations']}")

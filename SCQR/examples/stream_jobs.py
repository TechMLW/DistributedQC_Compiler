"""Streaming workload: jobs arrive over time (Poisson) and share one distributed system.

    python examples/stream_jobs.py
"""

if __name__ == "__main__":
    from scqr import SCQREngine

    engine = SCQREngine.from_config({
        "simulation": {"seed": 5, "mode": "network_simulation"},
        "qpus": {"count": 5, "qubits_per_qpu": 4, "communication_qubits": 4},
        "network": {"topology": "random", "density": 0.6, "link_capacity": {"min": 1, "max": 3}},
        "output": {"log_level": "ERROR"},
    })
    jobs = engine.generate_jobs(num_jobs=8, arrival_rate=0.01, workload="communication_pairs",
                                params={"num_qubits": 8, "num_pairs": 10})
    for policy, r in engine.compare_stream(jobs).items():
        print(r.summary())
        print(f"  network replay: late operations {r.metrics['netsim_late_operations']}, "
              f"occupancy violations {r.metrics['netsim_occupancy_violations']}")

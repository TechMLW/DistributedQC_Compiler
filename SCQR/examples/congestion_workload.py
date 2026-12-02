"""Communication-heavy workload that reliably exercises SCQR.

50 two-qubit interactions between random qubit pairs, grouped in layers of disjoint pairs so many
interactions are pending simultaneously. The network is a dense random graph with heterogeneous,
scarce link capacity (1-3 EPR slots) - SCQR can only help where alternative paths with spare capacity
exist (on a tree-like or uniformly saturated network every alternative is equally congested and
waiting is the right decision). Compare all three methods on identical inputs:

    python examples/congestion_workload.py
    python -m scqr run --circuit examples/congestion_workload.py --policy all --mode routing_plus_schedule \
        --set qpus.count=6 --set network.density=0.8 --set 'network.link_capacity={"min":1,"max":3}' \
        --set qpus.communication_qubits=8
"""

import numpy as np

from scqr.experiments.workloads import communication_pairs


def build_circuit(num_qubits: int = 20, num_pairs: int = 50, seed: int = 1):
    return communication_pairs(num_qubits=num_qubits, num_pairs=num_pairs, rng=np.random.default_rng(seed))


if __name__ == "__main__":
    from scqr import SCQREngine

    engine = SCQREngine.from_config({
        "simulation": {"seed": 3, "mode": "routing_plus_schedule"},
        "qpus": {"count": 6, "qubits_per_qpu": 4, "communication_qubits": 8},
        "network": {"topology": "random", "density": 0.8, "link_capacity": {"min": 1, "max": 3}},
        "output": {"log_level": "WARNING"},
    })
    for method, r in engine.compare(build_circuit()).items():
        m = r.metrics
        print(f"{method:<7} makespan={m['makespan']:>7g} remote={m['remote_operations']} "
              f"congestion_events={m['congestion_events']} rerouted={m['rerouted_operations']} "
              f"reconsidered={m['reconsidered_operations']} deferred={m['deferred_operations']} "
              f"defer_time={m['total_defer_time']:g} peakU={m['peak_utilization']:.2f}")

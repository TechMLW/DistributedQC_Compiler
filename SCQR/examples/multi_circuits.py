"""Several circuits in one file: define build_circuits() returning a list or {name: circuit} dict.

    python -m scqr run --circuit examples/multi_circuits.py --policy all
    python -m scqr run --circuit examples/multi_circuits.py --together --arrival-gap 40
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import QFTGate
from qiskit.circuit.random import random_circuit


def build_circuits():
    bell_chain = QuantumCircuit(6)
    bell_chain.h(0)
    for i in range(5):
        bell_chain.cx(i, i + 1)
    bell_chain.measure_all()

    qft = QuantumCircuit(6, name="qft6")
    qft.x([0, 2])
    qft.append(QFTGate(6), range(6))   # decomposed by the SCQR parser
    qft.measure_all()

    ring = QuantumCircuit(8)
    ring.h(range(8))
    for i in range(8):
        ring.cz(i, (i + 3) % 8)
    ring.measure_all()

    return {
        "bell_chain": bell_chain,
        "qft6": qft,
        "cz_ring8": ring,
        "random6": random_circuit(6, 5, measure=True, seed=11),
        "ops_list": [("h", [0]), ("cx", [0, 4]), ("ry", [4], [float(np.pi / 3)]), ("measure", [4], [], [0])],
    }


if __name__ == "__main__":
    from scqr import SCQREngine

    engine = SCQREngine.from_config({"qpus": {"count": 4, "qubits_per_qpu": 2},
                                     "simulation": {"mode": "qiskit_simulation"},
                                     "output": {"log_level": "ERROR"}})
    batch = engine.compare_many(list(build_circuits().items()))
    print(batch.summary())

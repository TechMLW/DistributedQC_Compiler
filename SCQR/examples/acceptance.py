"""First acceptance scenario (spec section 44): 8 qubits, 4 QPUs, communication-aware partitioning.

    python -m scqr run --circuit examples/acceptance.py --config configs/acceptance.yaml --explain
"""

from qiskit import QuantumCircuit


def build_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(8)
    for q in range(8):
        qc.h(q)
    for a, b in [(0, 1), (2, 3), (4, 5), (6, 7)]:   # strongly interacting pairs (colocated by the partitioner)
        qc.cx(a, b)
    for a, b in [(0, 4), (1, 5), (2, 6), (3, 7)]:   # concurrent cross-QPU interactions
        qc.cx(a, b)
    for q in range(8):
        qc.ry(0.1 * (q + 1), q)
    for a, b in [(0, 5), (1, 4), (2, 7), (3, 6)]:
        qc.cx(a, b)
    for a, b in [(0, 1), (2, 3), (4, 5), (6, 7)]:
        qc.cz(a, b)
    qc.measure_all()
    return qc


if __name__ == "__main__":
    from pathlib import Path

    from scqr import SCQREngine

    engine = SCQREngine.from_config(Path(__file__).resolve().parents[1] / "configs" / "acceptance.yaml")
    result = engine.run(build_circuit())
    print(result.summary())
    print(result.explain())

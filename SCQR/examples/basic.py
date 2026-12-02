"""Basic example from the SCQR specification: an 8-qubit circuit run through the full pipeline.

    python examples/basic.py
    python -m scqr run --circuit examples/basic.py --config configs/default.yaml
"""

from qiskit import QuantumCircuit


def build_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(8)
    qc.h(0)
    qc.h(1)
    qc.cx(0, 5)
    qc.ry(0.4, 5)
    qc.cx(5, 7)
    qc.cx(2, 6)
    qc.measure_all()
    return qc


if __name__ == "__main__":
    from pathlib import Path

    from scqr import SCQREngine

    engine = SCQREngine.from_config(Path(__file__).resolve().parents[1] / "configs" / "default.yaml")
    result = engine.run(build_circuit())
    print(result.summary())
    print(result.explain())

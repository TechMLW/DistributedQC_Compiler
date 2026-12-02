"""Explicit operation-list input (no QuantumCircuit needed)."""

operations = [
    {"gate": "h", "qubits": [0]},
    {"gate": "cx", "qubits": [0, 5]},
    {"gate": "ry", "qubits": [5], "params": [0.4]},
    ("cx", [5, 7]),
    ("cz", [2, 6]),
    {"gate": "measure", "qubits": [7], "clbits": [0]},
]
circuit = operations  # the CLI accepts a module-level `circuit` (QuantumCircuit or operation list)

if __name__ == "__main__":
    from scqr import SCQREngine

    result = SCQREngine.from_config({"simulation": {"mode": "qiskit_simulation"}}).run(operations)
    print([op.label for op in result.operations])
    print(result.summary())

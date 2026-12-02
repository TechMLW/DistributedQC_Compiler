"""Workload library and registry.

Nothing in SCQR assumes a particular algorithm; these generators only provide
reproducible benchmark circuits. New workloads can be added with
:func:`register_workload` or loaded from a Python file / OpenQASM file with
:func:`load_circuit_file`.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
from qiskit import QuantumCircuit, qasm2, qasm3

from scqr.errors import CircuitParseError

WorkloadFn = Callable[..., QuantumCircuit]
_REGISTRY: dict[str, WorkloadFn] = {}


def register_workload(name: str) -> Callable[[WorkloadFn], WorkloadFn]:
    def deco(fn: WorkloadFn) -> WorkloadFn:
        if name in _REGISTRY:
            raise ValueError(f"workload '{name}' already registered")
        _REGISTRY[name] = fn
        return fn
    return deco


def available_workloads() -> list[str]:
    return sorted(_REGISTRY)


def build_workload(name: str, rng: np.random.Generator | None = None, **params: Any) -> QuantumCircuit:
    if name not in _REGISTRY:
        raise CircuitParseError(f"unknown workload '{name}'; available: {available_workloads()}")
    return _REGISTRY[name](rng=rng if rng is not None else np.random.default_rng(0), **params)


# --------------------------------------------------------------------------- generators
@register_workload("bell")
def bell(rng=None, measure: bool = True) -> QuantumCircuit:
    qc = QuantumCircuit(2, name="bell")
    qc.h(0)
    qc.cx(0, 1)
    if measure:
        qc.measure_all()
    return qc


@register_workload("ghz")
def ghz(num_qubits: int = 8, rng=None, measure: bool = True) -> QuantumCircuit:
    qc = QuantumCircuit(num_qubits, name=f"ghz{num_qubits}")
    qc.h(0)
    for i in range(num_qubits - 1):
        qc.cx(i, i + 1)
    if measure:
        qc.measure_all()
    return qc


@register_workload("teleportation")
def teleportation(theta: float = 0.7, phi: float = 0.3, rng=None) -> QuantumCircuit:
    """Teleport RY(theta)RZ(phi)|0> from q0 to q2 using *deferred measurement*.

    Classical feed-forward is replaced by quantum-controlled corrections (CX, CZ)
    so the workload stays a static circuit, as SCQR's operation model requires.
    """
    qc = QuantumCircuit(3, 1, name="teleportation")
    qc.ry(theta, 0)
    qc.rz(phi, 0)
    qc.h(1)
    qc.cx(1, 2)
    qc.cx(0, 1)
    qc.h(0)
    qc.cx(1, 2)   # deferred X correction
    qc.cz(0, 2)   # deferred Z correction
    qc.rz(-phi, 2)  # undo the preparation so the ideal outcome is deterministic |0>
    qc.ry(-theta, 2)
    qc.measure(2, 0)
    return qc


@register_workload("qft")
def qft(num_qubits: int = 6, rng=None, measure: bool = True) -> QuantumCircuit:
    from qiskit.circuit.library import QFTGate
    qc = QuantumCircuit(num_qubits, name=f"qft{num_qubits}")
    for i in range(num_qubits):
        if i % 2 == 0:
            qc.x(i)
        else:
            qc.h(i)
    qc.append(QFTGate(num_qubits), range(num_qubits))  # decomposed by the SCQR parser
    if measure:
        qc.measure_all()
    return qc


@register_workload("adder")
def ripple_adder(bits: int = 3, a: int = 5, b: int = 3, rng=None) -> QuantumCircuit:
    """Cuccaro ripple-carry adder computing ``b <- a + b`` (Toffolis are decomposed by the parser)."""
    n = 2 * bits + 2
    qc = QuantumCircuit(n, bits + 1, name=f"adder{bits}")
    cin, a_reg, b_reg, cout = 0, list(range(1, 1 + bits)), list(range(1 + bits, 1 + 2 * bits)), n - 1
    for i in range(bits):
        if (a >> i) & 1:
            qc.x(a_reg[i])
        if (b >> i) & 1:
            qc.x(b_reg[i])

    def maj(c, bq, aq):
        qc.cx(aq, bq)
        qc.cx(aq, c)
        qc.ccx(c, bq, aq)

    def uma(c, bq, aq):
        qc.ccx(c, bq, aq)
        qc.cx(aq, c)
        qc.cx(c, bq)

    maj(cin, b_reg[0], a_reg[0])
    for i in range(1, bits):
        maj(a_reg[i - 1], b_reg[i], a_reg[i])
    qc.cx(a_reg[-1], cout)
    for i in reversed(range(1, bits)):
        uma(a_reg[i - 1], b_reg[i], a_reg[i])
    uma(cin, b_reg[0], a_reg[0])
    for i in range(bits):
        qc.measure(b_reg[i], i)
    qc.measure(cout, bits)
    return qc


@register_workload("qaoa")
def qaoa_maxcut(num_qubits: int = 8, layers: int = 1, edge_probability: float = 0.5,
                rng: np.random.Generator | None = None, measure: bool = True) -> QuantumCircuit:
    rng = rng if rng is not None else np.random.default_rng(0)
    edges = [(i, j) for i in range(num_qubits) for j in range(i + 1, num_qubits) if rng.random() < edge_probability]
    qc = QuantumCircuit(num_qubits, name=f"qaoa{num_qubits}")
    qc.h(range(num_qubits))
    for _ in range(layers):
        gamma, beta = float(rng.uniform(0, math.pi)), float(rng.uniform(0, math.pi))
        for i, j in edges:
            qc.cx(i, j)
            qc.rz(2 * gamma, j)
            qc.cx(i, j)
        for q in range(num_qubits):
            qc.rx(2 * beta, q)
    if measure:
        qc.measure_all()
    return qc


@register_workload("variational")
def hardware_efficient_ansatz(num_qubits: int = 8, layers: int = 2, rng: np.random.Generator | None = None,
                              measure: bool = True) -> QuantumCircuit:
    rng = rng if rng is not None else np.random.default_rng(0)
    qc = QuantumCircuit(num_qubits, name=f"hea{num_qubits}x{layers}")
    for _ in range(layers):
        for q in range(num_qubits):
            qc.ry(float(rng.uniform(0, 2 * math.pi)), q)
            qc.rz(float(rng.uniform(0, 2 * math.pi)), q)
        for q in range(0, num_qubits - 1, 2):
            qc.cz(q, q + 1)
        for q in range(1, num_qubits - 1, 2):
            qc.cx(q, q + 1)
    if measure:
        qc.measure_all()
    return qc


_ONE_Q = ("x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "sxdg")
_ROT = ("rx", "ry", "rz")
_TWO_Q = ("cx", "cz", "swap", "ecr")


@register_workload("random")
def random_circuit(num_qubits: int = 8, num_gates: int = 60, two_qubit_fraction: float = 0.4,
                   two_qubit_gates: tuple[str, ...] = ("cx", "cz"), rng: np.random.Generator | None = None,
                   measure: bool = True) -> QuantumCircuit:
    rng = rng if rng is not None else np.random.default_rng(0)
    qc = QuantumCircuit(num_qubits, name=f"random{num_qubits}x{num_gates}")
    for _ in range(num_gates):
        if num_qubits > 1 and rng.random() < two_qubit_fraction:
            a, b = (int(x) for x in rng.choice(num_qubits, 2, replace=False))
            getattr(qc, str(rng.choice(list(two_qubit_gates))))(a, b)
        elif rng.random() < 0.5:
            getattr(qc, str(rng.choice(_ROT)))(float(rng.uniform(0, 2 * math.pi)), int(rng.integers(num_qubits)))
        else:
            getattr(qc, str(rng.choice(_ONE_Q)))(int(rng.integers(num_qubits)))
    if measure:
        qc.measure_all()
    return qc


@register_workload("communication_pairs")
def communication_pairs(num_qubits: int = 16, num_pairs: int = 50, single_qubit_density: float = 0.5,
                        layer_width: int | None = None, rng: np.random.Generator | None = None,
                        measure: bool = True) -> QuantumCircuit:
    """Benchmark of ``num_pairs`` two-qubit interactions between random qubit pairs.

    Pairs are grouped into layers of up to ``layer_width`` disjoint pairs (default
    ``num_qubits // 2``) so that many interactions are concurrently pending - the
    regime in which network congestion arises. Each qubit receives a random
    rotation with probability ``single_qubit_density`` before each layer.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    if num_qubits < 2:
        raise CircuitParseError("communication_pairs needs at least 2 qubits")
    width = layer_width or num_qubits // 2
    qc = QuantumCircuit(num_qubits, name=f"pairs{num_pairs}")
    placed = 0
    while placed < num_pairs:
        for q in range(num_qubits):
            if rng.random() < single_qubit_density:
                getattr(qc, str(rng.choice(_ROT)))(float(rng.uniform(0, 2 * math.pi)), q)
        perm = [int(x) for x in rng.permutation(num_qubits)]
        for k in range(min(width, num_qubits // 2, num_pairs - placed)):
            qc.cx(perm[2 * k], perm[2 * k + 1])
            placed += 1
    if measure:
        qc.measure_all()
    return qc


# --------------------------------------------------------------------------- files
def load_circuit_file(path: str | Path) -> QuantumCircuit:
    """Load a circuit from ``.py`` (``build_circuit()`` or ``circuit``), ``.qasm`` (2 or 3) file."""
    path = Path(path)
    if not path.exists():
        raise CircuitParseError(f"circuit file not found: {path}")
    if path.suffix in (".qasm", ".qasm2", ".qasm3"):
        text = path.read_text(encoding="utf-8")
        return qasm3.loads(text) if "OPENQASM 3" in text else qasm2.loads(text)
    if path.suffix != ".py":
        raise CircuitParseError(f"unsupported circuit file type '{path.suffix}' (use .py or .qasm)")
    spec = importlib.util.spec_from_file_location(f"scqr_user_circuit_{path.stem}", path)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise CircuitParseError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if hasattr(module, "build_circuit"):
        qc = module.build_circuit()
    elif hasattr(module, "circuit"):
        qc = module.circuit
    else:
        raise CircuitParseError(f"{path} must define build_circuit() or a module-level 'circuit'")
    if not isinstance(qc, (QuantumCircuit, list)):
        raise CircuitParseError(f"{path}: expected a QuantumCircuit or an operation list")
    return qc

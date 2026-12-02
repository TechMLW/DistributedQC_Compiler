"""Quantum-correctness validation: original circuit vs routed distributed circuit.

Both circuits are executed with Qiskit Aer. The distribution of the original
circuit's classical register is compared with the same register of the routed
circuit using the total variation distance (TVD).

* If the original circuit only measures at the end, its *exact* output
  distribution is computed from the statevector and the routed circuit is
  sampled; otherwise both are sampled.
* If the original circuit has no measurements, every logical qubit is measured
  at the end of both circuits (routed: on its final physical slot).

Pass criterion: ``TVD <= max(validation.tvd_tolerance, 4 * expected sampling TVD)``
where the expected sampling TVD is ``sum_k sqrt(2 p_k (1 - p_k) / (pi N))`` per
sampled distribution (the mean absolute deviation of binomial counts).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from scqr.backends.qiskit_routed import RoutedCircuit


@dataclass
class ValidationReport:
    performed: bool
    passed: bool | None
    method: str
    tvd: float | None = None
    threshold: float | None = None
    shots: int = 0
    original_distribution: dict[str, float] = field(default_factory=dict)
    routed_distribution: dict[str, float] = field(default_factory=dict)
    reason: str = ""

    def to_dict(self) -> dict:
        return dict(vars(self))


def _normalize(counts: dict[str, int]) -> dict[str, float]:
    total = sum(counts.values())
    return {k: v / total for k, v in sorted(counts.items())}


def _expected_sampling_tvd(p: dict[str, float], n: int) -> float:
    return 0.5 * sum(math.sqrt(2 * q * (1 - q) / (math.pi * n)) for q in p.values())


def _tvd(p: dict[str, float], q: dict[str, float]) -> float:
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)


def _only_terminal_measurements(qc: QuantumCircuit) -> bool:
    measured: set[int] = set()
    for ci in qc.data:
        name = ci.operation.name
        qs = [qc.find_bit(q).index for q in ci.qubits]
        if name == "measure":
            measured.update(qs)
        elif name == "barrier":
            continue
        elif name == "reset" or measured.intersection(qs):
            return False
    return True


def _exact_distribution(qc: QuantumCircuit) -> dict[str, float]:
    """Exact distribution of the classical register for a circuit with terminal measurements only."""
    body = QuantumCircuit(qc.num_qubits)
    meas: dict[int, int] = {}
    for ci in qc.data:
        qs = [qc.find_bit(q).index for q in ci.qubits]
        if ci.operation.name == "measure":
            meas[qc.find_bit(ci.clbits[0]).index] = qs[0]
        elif ci.operation.name in ("barrier", "delay"):
            continue
        else:
            body.append(ci.operation, qs)
    probs = Statevector(body).probabilities_dict()
    out: dict[str, float] = {}
    n_c = qc.num_clbits
    for bits, pr in probs.items():
        if pr < 1e-12:
            continue
        cbits = ["0"] * n_c
        for c, q in meas.items():
            cbits[n_c - 1 - c] = bits[len(bits) - 1 - q]
        key = "".join(cbits)
        out[key] = out.get(key, 0.0) + pr
    return dict(sorted(out.items()))


class QiskitValidator:
    def __init__(self, shots: int, tvd_tolerance: float, max_qubits: int, seed: int,
                 method: str = "matrix_product_state") -> None:
        self.method = method
        self.shots = shots
        self.tol = tvd_tolerance
        self.max_qubits = max_qubits
        self.seed = seed

    def validate(self, original: QuantumCircuit, routed: RoutedCircuit) -> ValidationReport:
        if routed.num_qubits > self.max_qubits:
            return ValidationReport(False, None, "skipped", reason=(
                f"routed circuit has {routed.num_qubits} qubits > validation.max_qubits={self.max_qubits}; "
                "state-vector simulation skipped (routing/scheduling results are unaffected)"))
        orig = original.copy()
        rc = routed.circuit.copy()
        has_measure = any(ci.operation.name == "measure" for ci in orig.data)
        if not has_measure:
            # measure every logical qubit at the end (routed: on its final physical slot)
            orig = QuantumCircuit(*orig.qregs, ClassicalRegister(orig.num_qubits, "c"))
            orig.compose(original, inplace=True)
            orig.measure(range(original.num_qubits), range(original.num_qubits))
            rc = self._remeasure(routed, original.num_qubits)

        sim = AerSimulator(seed_simulator=self.seed, method=self.method)
        routed_counts = sim.run(rc, shots=self.shots).result().get_counts()
        routed_dist = _normalize(self._project(routed_counts))
        if _only_terminal_measurements(orig):
            p = _exact_distribution(orig)
            method = f"exact original vs sampled routed ({self.method})"
            noise = _expected_sampling_tvd(p, self.shots)
        else:
            orig_counts = AerSimulator(seed_simulator=self.seed + 1, method=self.method).run(orig, shots=self.shots).result().get_counts()
            p = _normalize(orig_counts if len(orig.cregs) == 1 else self._project(orig_counts))
            method = f"sampled original vs sampled routed ({self.method})"
            noise = _expected_sampling_tvd(p, self.shots) + _expected_sampling_tvd(routed_dist, self.shots)
        tvd = _tvd(p, routed_dist)
        threshold = max(self.tol, 4 * noise)
        return ValidationReport(True, tvd <= threshold, method, tvd, threshold, self.shots, p, routed_dist,
                                reason="" if tvd <= threshold else "routed distribution deviates from original")

    @staticmethod
    def _project(counts: dict[str, int]) -> dict[str, int]:
        """Keep only the ``c`` register (the first register is the right-most field)."""
        out: dict[str, int] = {}
        for key, v in counts.items():
            k = key.split()[-1]
            out[k] = out.get(k, 0) + v
        return out

    @staticmethod
    def _remeasure(routed: RoutedCircuit, n: int) -> QuantumCircuit:
        """Copy the routed circuit with an ``n``-bit ``c`` register and measure every logical qubit into it.

        Used only when the original circuit has no measurements, in which case the routed
        circuit's own ``c`` register is an unused 1-bit placeholder.
        """
        rc = routed.circuit
        c_new = ClassicalRegister(n, "c")
        others = [r for r in rc.cregs if r.name != "c"]
        qc = QuantumCircuit(*rc.qregs, c_new, *others)
        mapping = {}
        for reg in rc.cregs:
            if reg.name == "c":
                for bit in reg:
                    mapping[bit] = c_new[0]  # placeholder bit is never written
            else:
                target = next(r for r in others if r.name == reg.name)
                for i, bit in enumerate(reg):
                    mapping[bit] = target[i]
        qc.compose(rc, qubits=list(rc.qubits), clbits=[mapping[b] for b in rc.clbits], inplace=True)
        for l in range(n):
            qc.measure(routed.data_slots[routed.final_mapping[l]], c_new[l])
        return qc

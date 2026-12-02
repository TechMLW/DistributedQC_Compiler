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
from qiskit.circuit import ControlFlowOp
from qiskit.quantum_info import Statevector
from qiskit.result import marginal_distribution
from qiskit_aer import AerSimulator

from scqr.backends.qiskit_routed import RoutedCircuit


@dataclass
class ValidationReport:
    performed: bool
    passed: bool | None
    method: str
    level: str = "simulation"            # simulation | compositional | skipped
    tvd: float | None = None
    threshold: float | None = None
    shots: int = 0
    original_distribution: dict[str, float] = field(default_factory=dict)
    routed_distribution: dict[str, float] = field(default_factory=dict)
    reason: str = ""
    compositional: dict | None = None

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
        if isinstance(ci.operation, ControlFlowOp):  # dynamic circuit: feed-forward depends on outcomes
            return False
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


_IN_PROCESS_QUBITS = 14   # below this width direct simulation is always fast


def _simulate_worker(validator: "QiskitValidator", original, routed, queue) -> None:  # pragma: no cover - subprocess
    try:
        queue.put(("ok", validator.simulate(original, routed)))
    except Exception as exc:
        queue.put(("error", f"{type(exc).__name__}: {exc}"))


class QiskitValidator:
    def __init__(self, shots: int, tvd_tolerance: float, max_qubits: int, seed: int,
                 method: str = "matrix_product_state", strategy: str = "auto", simulate_max_qubits: int = 20,
                 timeout_s: float = 60.0) -> None:
        self.method = method
        self.shots = shots
        self.tol = tvd_tolerance
        self.max_qubits = max_qubits
        self.seed = seed
        self.strategy = strategy
        self.simulate_max_qubits = min(simulate_max_qubits, max_qubits)
        self.timeout_s = timeout_s

    def validate(self, original: QuantumCircuit, routed: RoutedCircuit, plan=None, dag=None) -> ValidationReport:
        """Tiered validation (see module docstring of :mod:`scqr.validation.compositional`).

        ``simulation``: whole routed circuit vs original (Aer). ``compositional``: verified gadgets +
        plan structure (needs ``plan`` and ``dag``). ``auto``: simulation when the routed circuit has at
        most ``simulate_max_qubits`` qubits and finishes within ``timeout_s``, else compositional.
        """
        can_compose = plan is not None and dag is not None
        if self.strategy == "compositional" or (
                self.strategy == "auto" and routed.num_qubits > self.simulate_max_qubits and can_compose):
            why = ("validation.strategy is compositional" if self.strategy == "compositional" else
                   f"routed circuit has {routed.num_qubits} qubits > simulate_max_qubits={self.simulate_max_qubits}")
            return self._compositional(plan, dag, why)
        if routed.num_qubits > self.max_qubits:
            return ValidationReport(performed=False, passed=None, method="skipped", level="skipped", reason=(
                f"routed circuit has {routed.num_qubits} qubits > validation.max_qubits={self.max_qubits}"))
        if routed.num_qubits <= _IN_PROCESS_QUBITS:
            return self.simulate(original, routed)
        # wider circuits: simulate in a child process with a time budget
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        proc = ctx.Process(target=_simulate_worker, args=(self, original, routed, queue), daemon=True)
        proc.start()
        proc.join(self.timeout_s)
        if proc.is_alive():
            proc.terminate()
            proc.join()
            if can_compose and self.strategy == "auto":
                return self._compositional(plan, dag, f"full simulation exceeded {self.timeout_s:g} s")
            return ValidationReport(performed=False, passed=None, method="skipped", level="skipped",
                                    reason=f"simulation exceeded validation.timeout_s={self.timeout_s:g}")
        status, payload = queue.get() if not queue.empty() else ("error", "simulation process ended without result")
        if status != "ok":
            raise RuntimeError(f"routed-circuit simulation failed: {payload}")
        return payload

    def _compositional(self, plan, dag, why: str) -> ValidationReport:
        from scqr.validation.compositional import validate_compositionally
        rep = validate_compositionally(plan, dag)
        return ValidationReport(performed=True, passed=rep.passed,
                                method="compositional: verified gadgets + plan structure",
                                level="compositional", reason=("" if rep.passed else "; ".join(
                                    rep.structural_problems[:5] or ["a distributed gadget failed verification"]))
                                + f" (used because {why})", compositional=rep.to_dict())

    def simulate(self, original: QuantumCircuit, routed: RoutedCircuit) -> ValidationReport:
        """Simulate the whole routed circuit and compare its output distribution with the original."""
        orig = original.copy()
        rc = routed.circuit.copy()
        has_measure = any(ci.operation.name == "measure" for ci in orig.data)
        if not has_measure:
            # measure every logical qubit at the end (routed: on its final physical slot)
            final = ClassicalRegister(original.num_qubits, "final")
            orig = QuantumCircuit(*original.qregs, final)
            orig.add_bits(original.clbits)
            for reg in original.cregs:
                orig.add_register(reg)
            orig.compose(original, qubits=list(original.qubits), clbits=list(original.clbits), inplace=True)
            orig.measure(list(original.qubits), list(final))
            rc = self._remeasure(routed, original.num_qubits)

        n_orig = orig.num_clbits
        sim = AerSimulator(seed_simulator=self.seed, method=self.method)
        routed_counts = sim.run(rc, shots=self.shots).result().get_counts()
        routed_dist = _normalize(self._project(routed_counts, n_orig))
        if _only_terminal_measurements(orig):
            p = _exact_distribution(orig)
            method = f"exact original vs sampled routed ({self.method})"
            noise = _expected_sampling_tvd(p, self.shots)
        else:
            orig_counts = AerSimulator(seed_simulator=self.seed + 1, method=self.method).run(orig, shots=self.shots).result().get_counts()
            p = _normalize(self._project(orig_counts, n_orig))
            method = f"sampled original vs sampled routed ({self.method})"
            noise = _expected_sampling_tvd(p, self.shots) + _expected_sampling_tvd(routed_dist, self.shots)
        tvd = _tvd(p, routed_dist)
        threshold = max(self.tol, 4 * noise)
        return ValidationReport(performed=True, passed=tvd <= threshold, method=method, level="simulation",
                                tvd=tvd, threshold=threshold, shots=self.shots, original_distribution=p,
                                routed_distribution=routed_dist,
                                reason="" if tvd <= threshold else "routed distribution deviates from original")

    @staticmethod
    def _project(counts: dict[str, int], n: int) -> dict[str, int]:
        """Marginal over the first ``n`` clbits (the original circuit's), as a flat bitstring."""
        return {k.replace(" ", ""): v for k, v in marginal_distribution(counts, list(range(n))).items()}

    @staticmethod
    def _remeasure(routed: RoutedCircuit, n: int) -> QuantumCircuit:
        """Copy of the routed circuit with a leading ``n``-bit register measuring every logical qubit.

        Used when the original circuit has no measurements. The new register comes first so that
        the projection "first ``n`` clbits" selects it.
        """
        rc = routed.circuit
        meas = ClassicalRegister(n, "final")
        qc = QuantumCircuit(*rc.qregs, meas)
        qc.add_bits(rc.clbits)
        for reg in rc.cregs:
            qc.add_register(reg)
        qc.compose(rc, qubits=list(rc.qubits), clbits=list(rc.clbits), inplace=True)
        for l in range(n):
            qc.measure(routed.data_slots[routed.final_mapping[l]], meas[l])
        return qc

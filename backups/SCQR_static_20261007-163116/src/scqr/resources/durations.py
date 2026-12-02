"""Local (single-QPU) operation durations."""

from __future__ import annotations

from scqr.circuit.operations import Operation, OperationKind
from scqr.config import TimingConfig


class DurationModel:
    """Durations of operations executed entirely inside one QPU.

    Remote two-qubit operations additionally require entanglement distribution;
    their timing is computed by :class:`scqr.resources.demand.DemandModel`.
    """

    def __init__(self, timing: TimingConfig) -> None:
        self.timing = timing

    def local_duration(self, op: Operation) -> float:
        kind = op.kind
        if kind is OperationKind.SINGLE_QUBIT:
            return self.timing.single_qubit_gate
        if kind is OperationKind.TWO_QUBIT:
            # SWAP is three CX in most native gate sets
            factor = 3.0 if op.gate_type == "swap" else 1.0
            return factor * self.timing.two_qubit_gate
        if kind is OperationKind.MEASUREMENT:
            return self.timing.measurement
        if kind is OperationKind.RESET:
            return self.timing.reset
        if kind is OperationKind.DELAY:
            return float(op.parameters[0])
        if kind is OperationKind.BARRIER:
            return 0.0
        raise ValueError(f"unknown operation kind {kind}")  # pragma: no cover

"""Mapping between canonical SCQR gate names and Qiskit gate objects."""

from __future__ import annotations

from typing import Callable, Sequence

from qiskit.circuit import Gate
from qiskit.circuit.library import (
    CXGate, CZGate, ECRGate, HGate, IGate, RXGate, RYGate, RZGate, SdgGate, SGate, SwapGate,
    SXdgGate, SXGate, TdgGate, TGate, UGate, XGate, YGate, ZGate,
)

from scqr.circuit.operations import GATE_SPECS, canonical_gate_name
from scqr.errors import UnsupportedOperationError

_CONSTRUCTORS: dict[str, Callable[..., Gate]] = {
    "id": IGate, "x": XGate, "y": YGate, "z": ZGate, "h": HGate, "s": SGate, "sdg": SdgGate,
    "t": TGate, "tdg": TdgGate, "sx": SXGate, "sxdg": SXdgGate, "rx": RXGate, "ry": RYGate,
    "rz": RZGate, "u": UGate, "cx": CXGate, "cz": CZGate, "swap": SwapGate, "ecr": ECRGate,
}


def make_gate(name: str, params: Sequence[float] = ()) -> Gate:
    """Instantiate the Qiskit gate for a canonical unitary gate name."""
    key = canonical_gate_name(name)
    if key not in _CONSTRUCTORS:
        raise UnsupportedOperationError(f"'{name}' is not a unitary gate")
    spec = GATE_SPECS[key]
    if len(params) != spec.num_params:
        raise UnsupportedOperationError(f"{spec.display} takes {spec.num_params} parameter(s), got {list(params)}")
    return _CONSTRUCTORS[key](*params)

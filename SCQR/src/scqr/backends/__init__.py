"""Execution backends: routed Qiskit circuits and discrete-event network simulators."""

from __future__ import annotations

from typing import Any

from scqr.backends.network_sim import PlanReplayer, SimulationKernel
from scqr.backends.netsquid_backend import NetSquidKernel, netsquid_available
from scqr.backends.sequence_backend import SequenceKernel, sequence_available
from scqr.errors import BackendUnavailableError


def available_network_backends() -> dict[str, bool]:
    return {"netsquid": netsquid_available(), "sequence": sequence_available()}


def resolve_network_backend(name: str) -> str:
    """Map ``auto`` to an installed simulator (NetSquid preferred), else validate the explicit choice."""
    avail = available_network_backends()
    if name == "auto":
        for candidate in ("netsquid", "sequence"):
            if avail[candidate]:
                return candidate
        raise BackendUnavailableError("no network simulator installed: pip install sequence (open source) or "
                                      "install NetSquid (registration required)")
    if not avail.get(name, False):
        hint = "pip install sequence" if name == "sequence" else "registration at https://netsquid.org required"
        raise BackendUnavailableError(f"network backend '{name}' is not installed ({hint})")
    return name


def make_kernel(name: str) -> SimulationKernel:
    resolved = resolve_network_backend(name)
    return NetSquidKernel() if resolved == "netsquid" else SequenceKernel()


__all__ = ["PlanReplayer", "SimulationKernel", "SequenceKernel", "NetSquidKernel", "make_kernel",
           "resolve_network_backend", "available_network_backends", "netsquid_available", "sequence_available"]


def run_network_simulation(plan, dag, topology, timing, cfg, seed: int, dynamics=None) -> dict[str, Any]:
    """Replay ``plan`` on the configured simulator and return its statistics."""
    return PlanReplayer(make_kernel(cfg.backend), topology, timing, cfg, dynamics).run(plan, dag, seed)

"""Exception hierarchy for SCQR.

Every error raised deliberately by the framework derives from :class:`SCQRError`
so callers can distinguish framework failures from programming errors.
"""

from __future__ import annotations


class SCQRError(Exception):
    """Base class for all SCQR errors."""


class ConfigurationError(SCQRError):
    """Invalid or inconsistent configuration."""


class NoCircuitDefinedError(SCQRError):
    """A Python file defines no circuit (e.g. a driver script found while scanning a directory)."""


class UnsupportedOperationError(SCQRError):
    """A circuit instruction cannot be represented in the SCQR operation model."""


class CircuitParseError(SCQRError):
    """A circuit or explicit operation list could not be parsed."""


class TopologyError(SCQRError):
    """Invalid network topology."""


class PartitioningError(SCQRError):
    """Logical qubits could not be partitioned onto the available QPUs."""


class MappingError(SCQRError):
    """Inconsistent logical -> physical -> QPU mapping."""


class RoutingError(SCQRError):
    """No route could be produced between two QPUs."""


class CapacityViolationError(SCQRError):
    """An attempt was made to commit a reservation that exceeds resource capacity.

    Committed capacity violations are never valid execution states (Principle 7),
    so the reservation ledger raises this instead of silently over-committing.
    """


class SchedulingError(SCQRError):
    """An operation could not be scheduled (e.g. no feasible start within the horizon)."""


class BackendUnavailableError(SCQRError):
    """A required execution backend (e.g. NetSquid) is not installed."""


class ValidationError(SCQRError):
    """A plan or result failed a correctness check."""

"""Congestion model and detector.

Congestion is computed from *scheduled / pending resource demand* relative to
capacity - never from the communication graph. For a resource ``r`` and the
interval ``I`` of a pending (tentative) reservation:

    U(r, I) = max_{t in I} D(r, t) / C(r, t)          (utilization_mode = peak)
    U(r, I) = (1/|I|) integral_I D(r, t) / C(r, t) dt  (utilization_mode = average)

Levels (thresholds configurable)::

    U <  threshold                 NORMAL
    threshold <= U < saturation    CONGESTED
    U == saturation                SATURATED
    U >  saturation                CAPACITY_VIOLATION  (only ever *projected*)
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Mapping

from scqr.config import CongestionConfig
from scqr.resources.ledger import EPS, Reservation, ReservationLedger


class CongestionLevel(str, Enum):
    NORMAL = "NORMAL"
    CONGESTED = "CONGESTED"
    SATURATED = "SATURATED"
    CAPACITY_VIOLATION = "CAPACITY_VIOLATION"


class UtilizationModel:
    """Classifies utilization values against the configured thresholds."""

    def __init__(self, cfg: CongestionConfig) -> None:
        self.cfg = cfg

    @property
    def trigger(self) -> float:
        return self.cfg.trigger_level

    def classify(self, u: float) -> CongestionLevel:
        if u > self.cfg.saturation + EPS:
            return CongestionLevel.CAPACITY_VIOLATION
        if abs(u - self.cfg.saturation) <= EPS:
            return CongestionLevel.SATURATED
        if u >= self.cfg.threshold - EPS:
            return CongestionLevel.CONGESTED
        return CongestionLevel.NORMAL

    def triggers(self, u: float) -> bool:
        return u >= self.trigger - EPS

    def utilization(self, ledger: ReservationLedger, resource: str, start: float, end: float,
                    extra: float = 0.0, include_tentative: bool = True, exclude_ops: Iterable[int] = ()) -> float:
        if self.cfg.utilization_mode == "average":
            return ledger.average_utilization(resource, start, end, extra, include_tentative, exclude_ops)
        return ledger.peak(resource, start, end, extra, include_tentative, exclude_ops).utilization


@dataclass
class CongestionEvent:
    """A detected (projected) congestion condition on one resource in one scheduling window."""

    event_id: int
    window: int
    time_start: float
    time_end: float
    peak_time: float
    resource: str
    capacity: float
    previous_demand: float      # committed demand at the peak instant (before pending proposals)
    new_demand: float           # committed + pending demand at the peak instant
    utilization: float
    trigger_threshold: float
    level: CongestionLevel
    hypothetical: bool          # True: projected from proposals (always True for violations)
    affected_operations: list[int]
    committed_contributors: list[int] = field(default_factory=list)
    action: str = "detected"    # updated by the policy: rerouted / kept / deferred / global_reroute ...

    def explain(self) -> str:
        kind = "projected " if self.hypothetical else ""
        if math.isinf(self.utilization):
            return (f"[window {self.window}] {self.resource} is unavailable at t={self.peak_time:g} (capacity 0, "
                    f"e.g. a link outage) while pending operations {self.affected_operations} need it; "
                    f"action: {self.action}")
        return (f"[window {self.window}] {kind}{self.level.value} on {self.resource} at t={self.peak_time:g}: "
                f"demand {self.previous_demand:g} -> {self.new_demand:g} of capacity {self.capacity:g} "
                f"(U={self.utilization:.2f}, trigger {self.trigger_threshold:.2f}); pending operations "
                f"{self.affected_operations} contribute; committed contributors {self.committed_contributors}; "
                f"action: {self.action}")

    def to_dict(self) -> dict:
        d = dict(vars(self))
        d["level"] = self.level.value
        d["explanation"] = self.explain()
        return d


class CongestionDetector:
    """Detects resources whose projected utilization reaches the trigger level."""

    def __init__(self, model: UtilizationModel) -> None:
        self.model = model
        self._ids = itertools.count()  # per-detector (per planning run) event numbering

    def detect(self, ledger: ReservationLedger, pending: Mapping[int, list[Reservation]], window: int,
               only_resources: Iterable[str] | None = None) -> list[CongestionEvent]:
        """One event per congested resource, evaluated over the intervals of pending reservations.

        ``pending`` maps operation id -> its tentative reservations in this window.
        """
        monitored = set(self.model.cfg.monitored_resources)
        by_resource: dict[str, list[Reservation]] = {}
        for res_list in pending.values():
            for r in res_list:
                if r.resource_id.split(":", 1)[0] in monitored:
                    by_resource.setdefault(r.resource_id, []).append(r)
        if only_resources is not None:
            keep = set(only_resources)
            by_resource = {k: v for k, v in by_resource.items() if k in keep}

        events: list[CongestionEvent] = []
        for resource in sorted(by_resource):
            worst = None
            for r in by_resource[resource]:
                u = self.model.utilization(ledger, resource, r.start, r.end)
                if worst is None or u > worst[0] + EPS:
                    worst = (u, r)
            if worst is None or not self.model.triggers(worst[0]):
                continue
            u, r = worst
            sample = ledger.peak(resource, r.start, r.end)
            t = sample.time
            pending_ops = {op for op, rl in pending.items() for x in rl
                           if x.resource_id == resource and x.start <= t + EPS / 2 < x.end}
            committed = sorted({x.operation_id for x in ledger.reservations(resource)
                                if x.status.value == "committed" and x.start <= t + EPS / 2 < x.end})
            events.append(CongestionEvent(
                event_id=next(self._ids), window=window, time_start=r.start, time_end=r.end, peak_time=t,
                resource=resource, capacity=sample.capacity,
                previous_demand=ledger.demand_at(resource, t, include_tentative=False),
                new_demand=sample.demand, utilization=u, trigger_threshold=self.model.trigger,
                level=self.model.classify(u), hypothetical=True,
                affected_operations=sorted(pending_ops), committed_contributors=committed))
        return events

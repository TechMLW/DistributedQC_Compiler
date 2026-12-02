"""Time-indexed reservation ledger.

The ledger stores reservations of resources over half-open time intervals and
answers utilization queries

    U(r, t) = D(r, t) / C(r, t)

where ``D`` is the summed demand of the reservations active at ``t`` and ``C``
is the (possibly time-varying) capacity.

Reservation lifecycle::

    TENTATIVE  - a proposal (candidate route under evaluation). Counted in
                 *projected* utilization, never in committed utilization.
                 Tentative state may exceed capacity: that is a hypothetical
                 violation used for diagnostics only.
    COMMITTED  - part of the execution plan. The ledger refuses (raises
                 CapacityViolationError) any commit that would make committed
                 utilization exceed 1.0 at any instant.
    RELEASED   - withdrawn; no longer counted.
"""

from __future__ import annotations

import bisect
import itertools
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Sequence

from scqr.errors import CapacityViolationError
from scqr.resources.demand import ResourceDemand, ResourceId

EPS = 1e-9


class ReservationStatus(str, Enum):
    TENTATIVE = "tentative"
    COMMITTED = "committed"
    RELEASED = "released"


@dataclass
class Reservation:
    reservation_id: int
    demand: ResourceDemand
    status: ReservationStatus = ReservationStatus.TENTATIVE
    route: str | None = None

    @property
    def operation_id(self) -> int:
        return self.demand.operation_id

    @property
    def resource_id(self) -> ResourceId:
        return self.demand.resource_id

    @property
    def start(self) -> float:
        return self.demand.start_time

    @property
    def end(self) -> float:
        return self.demand.end_time

    @property
    def amount(self) -> float:
        return self.demand.demand

    def to_dict(self) -> dict:
        d = self.demand.to_dict()
        d.update(reservation_id=self.reservation_id, status=self.status.value, route=self.route)
        return d


@dataclass(frozen=True)
class CapacityWindowSpec:
    start: float
    end: float
    capacity: float


@dataclass
class CapacityProfile:
    """Piecewise-constant capacity: ``base`` except inside override windows.

    Windows must not overlap (use :func:`scqr.hardware.dynamics.merge_windows`); they
    are kept sorted so lookups are logarithmic even with many failure events.
    """

    base: float
    windows: list[CapacityWindowSpec] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.windows = sorted(self.windows, key=lambda w: w.start)
        for a, b in zip(self.windows, self.windows[1:]):
            if b.start < a.end:
                raise ValueError("capacity windows overlap; merge them first")
        self._starts = [w.start for w in self.windows]

    def at(self, t: float) -> float:
        i = bisect.bisect_right(self._starts, t) - 1
        if i >= 0 and t < self.windows[i].end:
            return self.windows[i].capacity
        return self.base

    def breakpoints(self, start: float, end: float) -> list[float]:
        pts = []
        for w in self.windows:
            for p in (w.start, w.end):
                if start < p < end:
                    pts.append(p)
        return pts

    def change_points_after(self, t: float) -> list[float]:
        return sorted({p for w in self.windows for p in (w.start, w.end) if t < p < math.inf})


@dataclass(frozen=True)
class UtilizationSample:
    utilization: float
    demand: float
    capacity: float
    time: float


class _ResourceTrack:
    """Reservations of one resource kept sorted by start time."""

    def __init__(self) -> None:
        self.starts: list[float] = []
        self.items: list[Reservation] = []
        self.max_duration = 0.0

    def add(self, r: Reservation) -> None:
        i = bisect.bisect_right(self.starts, r.start)
        self.starts.insert(i, r.start)
        self.items.insert(i, r)
        self.max_duration = max(self.max_duration, r.end - r.start)

    def remove(self, r: Reservation) -> None:
        lo = bisect.bisect_left(self.starts, r.start)
        for i in range(lo, len(self.items)):
            if self.items[i] is r:
                del self.items[i]
                del self.starts[i]
                return
        raise KeyError(r.reservation_id)

    def overlapping(self, start: float, end: float) -> Iterable[Reservation]:
        lo = bisect.bisect_left(self.starts, start - self.max_duration - EPS)
        hi = bisect.bisect_left(self.starts, end)
        for r in self.items[lo:hi]:
            if r.end > start + EPS and r.start < end - EPS:
                yield r


class ReservationLedger:
    """Stores tentative and committed reservations and enforces the absolute capacity rule."""

    def __init__(self, capacities: dict[ResourceId, CapacityProfile]) -> None:
        self.capacities = dict(capacities)
        self._tracks: dict[ResourceId, _ResourceTrack] = {r: _ResourceTrack() for r in capacities}
        self._ids = itertools.count()
        self.by_operation: dict[int, list[Reservation]] = {}

    # ------------------------------------------------------------ capacity
    def capacity(self, resource: ResourceId, t: float) -> float:
        return self.capacities[resource].at(t)

    def _track(self, resource: ResourceId) -> _ResourceTrack:
        if resource not in self._tracks:
            raise KeyError(f"unknown resource {resource}")
        return self._tracks[resource]

    # ------------------------------------------------------------ queries
    def _active(self, resource: ResourceId, start: float, end: float, include_tentative: bool,
                exclude_ops: frozenset[int]) -> list[Reservation]:
        out = []
        for r in self._track(resource).overlapping(start, end):
            if r.operation_id in exclude_ops:
                continue
            if r.status is ReservationStatus.COMMITTED or (include_tentative and r.status is ReservationStatus.TENTATIVE):
                out.append(r)
        return out

    def demand_at(self, resource: ResourceId, t: float, include_tentative: bool = True,
                  exclude_ops: Iterable[int] = ()) -> float:
        ex = frozenset(exclude_ops)
        return sum(r.amount for r in self._active(resource, t, t + EPS, include_tentative, ex)
                   if r.start <= t + EPS / 2 < r.end)

    def peak(self, resource: ResourceId, start: float, end: float, extra_demand: float = 0.0,
             include_tentative: bool = True, exclude_ops: Iterable[int] = ()) -> UtilizationSample:
        """Maximum of ``(D(t) + extra) / C(t)`` over ``t in [start, end)``."""
        ex = frozenset(exclude_ops)
        if end <= start:
            end = start + EPS
        active = self._active(resource, start, end, include_tentative, ex)
        points = {start}
        points.update(r.start for r in active if start < r.start < end)
        points.update(self.capacities[resource].breakpoints(start, end))
        best = UtilizationSample(-1.0, 0.0, 0.0, start)
        for t in sorted(points):
            d = extra_demand + sum(r.amount for r in active if r.start <= t + EPS / 2 < r.end)
            c = self.capacity(resource, t)
            u = (math.inf if d > EPS else 0.0) if c <= 0 else d / c
            if u > best.utilization + EPS:
                best = UtilizationSample(u, d, c, t)
        return best

    def average_utilization(self, resource: ResourceId, start: float, end: float, extra_demand: float = 0.0,
                            include_tentative: bool = True, exclude_ops: Iterable[int] = ()) -> float:
        """Time-averaged utilization over ``[start, end)``."""
        if end <= start:
            return self.peak(resource, start, end, extra_demand, include_tentative, exclude_ops).utilization
        ex = frozenset(exclude_ops)
        active = self._active(resource, start, end, include_tentative, ex)
        points = sorted({start, end, *(p for r in active for p in (r.start, r.end) if start < p < end),
                         *self.capacities[resource].breakpoints(start, end)})
        total = 0.0
        for a, b in zip(points, points[1:]):
            d = extra_demand + sum(r.amount for r in active if r.start <= a + EPS / 2 < r.end)
            c = self.capacity(resource, a)
            if c <= 0:
                if d > EPS:
                    return math.inf
                continue
            total += (d / c) * (b - a)
        return total / (end - start)

    def fits(self, demands: Sequence[ResourceDemand], include_tentative: bool = False,
             exclude_ops: Iterable[int] = (), limit: float = 1.0) -> bool:
        """True if adding ``demands`` keeps utilization <= ``limit`` everywhere.

        Demands of the same operation on the same resource are summed.
        """
        ex = frozenset(exclude_ops)
        for d in demands:
            same = sum(o.demand for o in demands if o is not d and o.resource_id == d.resource_id
                       and o.start_time < d.end_time and d.start_time < o.end_time)
            s = self.peak(d.resource_id, d.start_time, d.end_time, d.demand + same, include_tentative, ex)
            if s.utilization > limit + EPS:
                return False
        return True

    # ------------------------------------------------------------ mutation
    def add_tentative(self, demands: Sequence[ResourceDemand], route: str | None = None) -> list[Reservation]:
        out = []
        for d in demands:
            r = Reservation(next(self._ids), d, ReservationStatus.TENTATIVE, route)
            self._track(d.resource_id).add(r)
            self.by_operation.setdefault(d.operation_id, []).append(r)
            out.append(r)
        return out

    def release(self, reservations: Iterable[Reservation]) -> None:
        for r in reservations:
            if r.status is ReservationStatus.RELEASED:
                continue
            self._track(r.resource_id).remove(r)
            r.status = ReservationStatus.RELEASED
            ops = self.by_operation.get(r.operation_id, [])
            if r in ops:
                ops.remove(r)

    def commit(self, reservations: Sequence[Reservation]) -> None:
        """Commit tentative reservations atomically; raises if committed capacity would be exceeded."""
        pending = [r for r in reservations if r.status is ReservationStatus.TENTATIVE]
        own = frozenset(r.operation_id for r in pending)
        for r in pending:
            same = sum(o.amount for o in pending if o is not r and o.resource_id == r.resource_id
                       and o.start < r.end and r.start < o.end)
            s = self.peak(r.resource_id, r.start, r.end, r.amount + same, include_tentative=False,
                          exclude_ops=own)
            if s.utilization > 1.0 + EPS:
                raise CapacityViolationError(
                    f"committing operation {r.operation_id} on {r.resource_id} would reach utilization "
                    f"{s.utilization:.3f} (demand {s.demand:g} / capacity {s.capacity:g} at t={s.time:g})")
        for r in pending:
            r.status = ReservationStatus.COMMITTED

    def reserve(self, demands: Sequence[ResourceDemand], route: str | None = None) -> list[Reservation]:
        """Add and commit in one step (raises without side effects if infeasible)."""
        res = self.add_tentative(demands, route)
        try:
            self.commit(res)
        except CapacityViolationError:
            self.release(res)
            raise
        return res

    # ------------------------------------------------------------ inspection
    def reservations(self, resource: ResourceId | None = None,
                     status: ReservationStatus | None = None) -> list[Reservation]:
        tracks = [self._track(resource)] if resource else self._tracks.values()
        out = [r for t in tracks for r in t.items if status is None or r.status is status]
        return sorted(out, key=lambda r: (r.start, r.reservation_id))

    def next_release_times(self, resources: Iterable[ResourceId], after: float, include_tentative: bool = False,
                           exclude_ops: Iterable[int] = ()) -> list[float]:
        """Times > ``after`` at which demand on any of ``resources`` decreases or capacity changes."""
        ex = frozenset(exclude_ops)
        pts: set[float] = set()
        for res in resources:
            for r in self._track(res).items:
                counted = r.status is ReservationStatus.COMMITTED or (
                    include_tentative and r.status is ReservationStatus.TENTATIVE)
                if counted and r.operation_id not in ex and r.end > after + EPS:
                    pts.add(r.end)
            pts.update(self.capacities[res].change_points_after(after))
        return sorted(pts)

    def timeline(self, resource: ResourceId, include_tentative: bool = False) -> list[tuple[float, float, float]]:
        """Step function ``[(t, demand, capacity), ...]`` of committed (optionally projected) demand."""
        rs = [r for r in self._track(resource).items
              if r.status is ReservationStatus.COMMITTED or (include_tentative and r.status is ReservationStatus.TENTATIVE)]
        pts = sorted({0.0, *(p for r in rs for p in (r.start, r.end)),
                      *(p for w in self.capacities[resource].windows for p in (w.start, w.end))})
        return [(t, sum(r.amount for r in rs if r.start <= t + EPS / 2 < r.end), self.capacity(resource, t))
                for t in pts]

    def audit(self) -> list[str]:
        """Verify that no committed state exceeds capacity. Returns violation descriptions (empty if valid)."""
        problems = []
        for res in self._tracks:
            for t, d, c in self.timeline(res):
                if d > c + EPS:
                    problems.append(f"{res} at t={t:g}: committed demand {d:g} > capacity {c:g}")
        return problems

    @property
    def resources(self) -> list[ResourceId]:
        return sorted(self._tracks)

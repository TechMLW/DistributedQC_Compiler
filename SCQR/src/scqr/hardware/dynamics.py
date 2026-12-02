"""Time-varying network conditions.

A :class:`NetworkDynamics` object turns the ``dynamics`` configuration into a
per-link timeline:

* explicit events - ``down`` / ``up`` (availability), ``capacity`` (new
  capacity), ``latency`` (new latency), each at a given time;
* random failures - per link a Poisson process of failures (``rate`` per time
  unit) with exponentially distributed downtimes (``mean_downtime``), drawn
  from the seeded stream ``"dynamics"`` over ``[0, horizon)``.

It is consumed in two places:

* **planning** - (announced events only, see :meth:`announced`) :meth:`capacity_windows` gives each link a piecewise-constant
  capacity ``C(r, t)`` (0 while down) and :meth:`latency_at` gives the latency
  in force when an operation starts; SCQR therefore sees an outage as an
  infinitely congested resource and reroutes around it, while static routing
  waits for the link to return;
* **runtime** (discrete-event execution) - all events, including random
  failures the planner could not foresee, drive link state changes inside the
  simulation (see :mod:`scqr.backends.runtime`).
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from scqr.errors import ConfigurationError
from scqr.hardware.topology import NetworkTopology, link_key

EVENT_TYPES = ("down", "up", "capacity", "latency")
DYNAMICS_STREAM = "dynamics"


@dataclass(frozen=True, order=True)
class LinkEvent:
    time: float
    link: tuple[int, int]
    type: str
    value: float | None = None
    source: str = "explicit"   # explicit | random_failure

    def to_dict(self) -> dict[str, Any]:
        return {"time": self.time, "link": list(self.link), "type": self.type, "value": self.value,
                "source": self.source}


@dataclass
class _Segment:
    start: float
    up: bool
    capacity: int
    latency: float


@dataclass
class NetworkDynamics:
    topology: NetworkTopology
    events: list[LinkEvent] = field(default_factory=list)

    def __post_init__(self) -> None:
        for e in self.events:
            if e.type not in EVENT_TYPES:
                raise ConfigurationError(f"dynamics event type must be one of {EVENT_TYPES}, got {e.type!r}")
            if e.link not in self.topology.links:
                raise ConfigurationError(f"dynamics event refers to unknown link {e.link}")
            if e.type in ("capacity", "latency") and (e.value is None or e.value < 0):
                raise ConfigurationError(f"dynamics '{e.type}' event needs a non-negative value")
            if e.time < 0:
                raise ConfigurationError("dynamics event time must be >= 0")
        self.events.sort()
        self._segments: dict[tuple[int, int], list[_Segment]] = {}
        for key, link in self.topology.links.items():
            segs = [_Segment(0.0, link.available, link.capacity, link.latency)]
            for e in (e for e in self.events if e.link == key):
                cur = segs[-1]
                nxt = _Segment(e.time, cur.up, cur.capacity, cur.latency)
                if e.type == "down":
                    nxt.up = False
                elif e.type == "up":
                    nxt.up = True
                elif e.type == "capacity":
                    nxt.capacity = int(e.value)  # type: ignore[arg-type]
                else:
                    nxt.latency = float(e.value)  # type: ignore[arg-type]
                if math.isclose(cur.start, e.time):
                    segs[-1] = nxt
                else:
                    segs.append(nxt)
            self._segments[key] = segs
        self._starts = {k: [s.start for s in v] for k, v in self._segments.items()}

    # ---------------------------------------------------------------- factory
    @classmethod
    def from_config(cls, topology: NetworkTopology, cfg, rng: np.random.Generator | None) -> "NetworkDynamics":
        events = [LinkEvent(float(e["time"]), link_key(*e["link"]), str(e["type"]),
                            None if e.get("value") is None else float(e["value"]))
                  for e in cfg.events]
        rf = cfg.random_failures
        if rf.rate > 0:
            if rng is None:
                raise ConfigurationError("random failures need a seeded generator")
            for key in sorted(topology.links):
                t = 0.0
                while True:
                    t += float(rng.exponential(1.0 / rf.rate))
                    if t >= rf.horizon:
                        break
                    down = float(rng.exponential(rf.mean_downtime))
                    events.append(LinkEvent(t, key, "down", None, "random_failure"))
                    events.append(LinkEvent(t + down, key, "up", None, "random_failure"))
                    t += down
        return cls(topology, events)

    @property
    def is_static(self) -> bool:
        return not self.events

    def announced(self) -> "NetworkDynamics | None":
        """Only the explicit (announced) events - what a planner can know in advance.

        Random failures are realised only during runtime simulation.
        """
        explicit = [e for e in self.events if e.source == "explicit"]
        return NetworkDynamics(self.topology, explicit) if explicit else None

    # ---------------------------------------------------------------- queries
    def _segment(self, key: tuple[int, int], t: float) -> _Segment:
        i = bisect.bisect_right(self._starts[key], t) - 1
        return self._segments[key][max(i, 0)]

    def latency_at(self, a: int, b: int, t: float) -> float:
        return self._segment(link_key(a, b), t).latency

    def max_latency(self, a: int, b: int, t0: float, t1: float) -> float:
        """Largest latency in force at any time in ``[t0, t1]``."""
        key = link_key(a, b)
        segs = self._segments[key]
        i = max(bisect.bisect_right(self._starts[key], t0) - 1, 0)
        best = segs[i].latency
        for s in segs[i + 1:]:
            if s.start > t1:
                break
            best = max(best, s.latency)
        return best

    def scheduled_outage(self, a: int, b: int, t0: float, t1: float) -> bool:
        """True if an *explicit* (announced) ``down`` event for the link falls inside ``(t0, t1)``.

        Random failures are unknown in advance and therefore never reported here.
        """
        key = link_key(a, b)
        return any(e.link == key and e.type == "down" and e.source == "explicit" and t0 < e.time < t1
                   for e in self.events)

    def is_up(self, a: int, b: int, t: float) -> bool:
        return self._segment(link_key(a, b), t).up

    def capacity_at(self, a: int, b: int, t: float) -> int:
        key = link_key(a, b)
        seg = self._segment(key, t)
        if not seg.up:
            return 0
        return int(math.floor(seg.capacity * self.topology.links[key].availability + 1e-9))

    def capacity_windows(self, a: int, b: int) -> list[tuple[float, float, int]]:
        """``(start, end, capacity)`` segments that differ from the link's base effective capacity."""
        key = link_key(a, b)
        base = self.topology.links[key].effective_capacity
        segs = self._segments[key]
        out = []
        for i, s in enumerate(segs):
            end = segs[i + 1].start if i + 1 < len(segs) else math.inf
            cap = 0 if not s.up else int(math.floor(s.capacity * self.topology.links[key].availability + 1e-9))
            if cap != base and end > s.start:
                out.append((s.start, end, cap))
        return out

    def summary(self) -> dict[str, Any]:
        downtime = 0.0
        for key, segs in self._segments.items():
            for i, s in enumerate(segs):
                if not s.up and i + 1 < len(segs):
                    downtime += segs[i + 1].start - s.start
        return {"events": len(self.events),
                "random_failures": sum(e.source == "random_failure" and e.type == "down" for e in self.events),
                "total_link_downtime": downtime}

    def to_list(self) -> list[dict[str, Any]]:
        return [e.to_dict() for e in self.events]


def merge_windows(base: float, *window_lists: Sequence[tuple[float, float, float]]
                  ) -> list[tuple[float, float, float]]:
    """Merge override windows into non-overlapping segments; overlapping overrides take the minimum."""
    points = sorted({p for wl in window_lists for w in wl for p in (w[0], w[1])})
    out: list[tuple[float, float, float]] = []
    for a, b in zip(points, points[1:]):
        mid = a if math.isinf(b) else (a + b) / 2
        caps = [w[2] for wl in window_lists for w in wl if w[0] <= mid < w[1]]
        if caps:
            cap = min(caps)
            if out and out[-1][1] == a and out[-1][2] == cap:
                out[-1] = (out[-1][0], b, cap)
            else:
                out.append((a, b, cap))
    return out


"""Per-window planning state shared between the planner and the routing policies."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from scqr.resources.demand import DemandModel, RemoteTiming, ResourceDemand
from scqr.resources.ledger import Reservation, ReservationLedger
from scqr.routing.routes import Route, RouteGenerator
from scqr.scheduling.plan import ExecutionKind

if TYPE_CHECKING:  # pragma: no cover
    from scqr.algorithm.congestion import CongestionDetector, CongestionEvent
    from scqr.algorithm.objective import RouteObjective
    from scqr.algorithm.rerouting import RerouteDecision


@dataclass
class Proposal:
    """A pending (not yet committed) placement of one operation in time and on resources."""

    operation_id: int
    label: str
    gate_type: str
    kind: ExecutionKind
    logical_qubits: tuple[int, ...]
    qpus: tuple[int, ...]             # (src, dst) for remote/move, (qpu,) for local
    ready: float
    start: float
    duration: float
    route: Route | None = None
    initial_route: Route | None = None
    timing: RemoteTiming | None = None
    demands: list[ResourceDemand] = field(default_factory=list)
    reservations: list[Reservation] = field(default_factory=list)
    reroute_count: int = 0
    priority: float = 0.0             # criticality (DAG bottom level); higher = more critical

    @property
    def end(self) -> float:
        return self.start + self.duration

    @property
    def is_routable(self) -> bool:
        return self.kind in (ExecutionKind.REMOTE, ExecutionKind.MOVE)


@dataclass
class WindowContext:
    """Everything a routing policy may read or change while handling one scheduling window."""

    index: int
    ledger: ReservationLedger
    demand_model: DemandModel
    route_gen: RouteGenerator
    detector: "CongestionDetector"
    objective: "RouteObjective"
    proposals: dict[int, Proposal]
    events: list["CongestionEvent"] = field(default_factory=list)
    decisions: list["RerouteDecision"] = field(default_factory=list)
    reconsidered: set[int] = field(default_factory=set)

    def pending_reservations(self) -> dict[int, list[Reservation]]:
        return {oid: p.reservations for oid, p in self.proposals.items() if p.reservations}

    def remote_proposals(self) -> list[Proposal]:
        return [p for _, p in sorted(self.proposals.items()) if p.is_routable]

    def demands_for(self, p: Proposal, route: Route, start: float | None = None
                    ) -> tuple[list[ResourceDemand], RemoteTiming]:
        return self.demand_model.remote_demands(p.operation_id, p.gate_type, route,
                                                p.start if start is None else start)

    def set_route(self, p: Proposal, route: Route, start: float | None = None) -> None:
        """Release ``p``'s tentative reservations and propose ``route`` instead (still tentative)."""
        self.ledger.release(p.reservations)
        if start is not None:
            p.start = start
        demands, timing = self.demands_for(p, route)
        p.route, p.timing, p.demands, p.duration = route, timing, demands, timing.total
        p.reservations = self.ledger.add_tentative(demands, route=route.short)

    def withdraw(self, p: Proposal) -> None:
        self.ledger.release(p.reservations)
        p.reservations = []

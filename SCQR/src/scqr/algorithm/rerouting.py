"""Routing policies: static (Baseline A), global rerouting (Baseline B) and SCQR (Baseline C).

All policies operate on the *pending* proposals of one scheduling window; committed
reservations from earlier windows are never modified.

SCQR selective rerouting (``SelectiveReroutePolicy.on_congestion``):

1.  detect resources whose projected utilization reaches the trigger level;
2.  identify the pending operations whose reservations contribute to the peak;
3.  leave every other operation untouched;
4.  generate alternative routes for each affected operation (K-shortest
    candidates plus a path that avoids the congested resource);
5.  score every candidate with the SCQR objective (:mod:`scqr.algorithm.objective`);
6.  pick the single (operation, route) pair with the largest objective improvement;
7.  release the operation's old tentative reservation;
8.  place the new tentative reservation;
9.  recompute utilization;
10. keep the change - it was only selected if feasible and improving by at least
    ``scqr.min_improvement``;
11. repeat until no trigger remains or no improving move exists.
"""

from __future__ import annotations

import itertools
import logging
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

from scqr.algorithm.congestion import CongestionEvent
from scqr.algorithm.objective import CandidateEvaluation, RouteObjective
from scqr.config import SCQRAlgorithmConfig
from scqr.logging_utils import get_logger, log_event
from scqr.resources.demand import parse_link_resource, resource_kind
from scqr.resources.ledger import EPS
from scqr.routing.routes import Route
from scqr.scheduling.window import Proposal, WindowContext


LOG = get_logger("algorithm.rerouting")


def _describe_resource(resource: str) -> str:
    kind = resource_kind(resource)
    if kind == "link":
        a, b = parse_link_resource(resource)
        return f"Link QPU{a}-QPU{b}"
    q = resource.split(":", 1)[1]
    return f"Communication qubits of QPU{q}" if kind == "comm" else f"Local gate slots of QPU{q}"


@dataclass
class RerouteDecision:
    """Explainable record of one rerouting evaluation (applied or rejected)."""

    decision_id: int
    policy: str
    window: int
    operation_id: int
    operation_label: str
    source_qpu: int
    destination_qpu: int
    old_route: str
    trigger: str                    # "congestion" | "capacity" | "global"
    trigger_resource: str | None
    trigger_event_id: int | None
    utilization_before: float | None   # trigger resource, before the change
    route_utilization_before: float    # max utilization along the old route
    candidate_routes: list[str]
    candidate_costs: list[dict]
    selected_route: str
    utilization_after: float | None
    route_utilization_after: float
    cost_before: float
    cost_after: float
    applied: bool
    reason: str

    def explain(self) -> str:
        lines = [f"Operation {self.operation_id} ({self.operation_label}) requested communication from "
                 f"QPU{self.source_qpu} to QPU{self.destination_qpu}.",
                 "", "Selected route:" if not self.applied else "Initially selected route:",
                 "  " + " -> ".join(f"QPU{n}" for n in self.old_route.split("->"))]
        if self.trigger_resource and self.utilization_before is not None:
            if math.isinf(self.utilization_before):
                lines += ["", f"{_describe_resource(self.trigger_resource)} is unavailable at that time "
                              f"(zero capacity, e.g. a link outage)."]
            else:
                lines += ["", f"{_describe_resource(self.trigger_resource)} reached {self.utilization_before:.2f} "
                              f"utilization (projected)."]
        if self.applied:
            before = ("unavailable" if math.isinf(self.route_utilization_before)
                      else f"{self.route_utilization_before:.2f}")
            lines += ["", "Alternative route:", "  " + " -> ".join(f"QPU{n}" for n in self.selected_route.split("->")),
                      "", f"Projected maximum utilization: {self.route_utilization_after:.2f} "
                          f"(was {before} on the old route)"]
            if (self.utilization_after is not None and self.trigger_resource
                    and not math.isinf(self.utilization_after)):
                lines.append(f"{_describe_resource(self.trigger_resource)} utilization after the change: "
                             f"{self.utilization_after:.2f}")
        lines += ["", self.reason]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        d = dict(vars(self))
        d["explanation"] = self.explain()
        return d


class RoutingPolicy(ABC):
    """Strategy invoked by the planner once per scheduling window."""

    name = "abstract"
    #: whether alternative routes may be used to resolve capacity conflicts and deferrals
    allows_alternatives = False

    def __init__(self, cfg: SCQRAlgorithmConfig) -> None:
        self.cfg = cfg
        self._ids = itertools.count()

    @abstractmethod
    def on_congestion(self, ctx: WindowContext) -> None:
        """Detect congestion among ``ctx.proposals`` and (optionally) change routes."""

    # --------------------------------------------------------------- helpers
    def candidates(self, ctx: WindowContext, p: Proposal, avoid: str | None = None) -> list[Route]:
        src, dst = p.qpus
        routes = {r.nodes: r for r in ctx.route_gen.candidates(src, dst)}
        if p.route is not None:
            routes.setdefault(p.route.nodes, p.route)
        if avoid is not None:
            kind = resource_kind(avoid)
            alt = None
            if kind == "link":
                alt = ctx.route_gen.avoiding(src, dst, excluded_links=[parse_link_resource(avoid)])
            elif kind == "comm":
                q = int(avoid.split(":", 1)[1])
                if q not in (src, dst):
                    alt = ctx.route_gen.avoiding(src, dst, excluded_nodes=[q])
            if alt is not None:
                routes.setdefault(alt.nodes, alt)
        return sorted(routes.values(), key=lambda r: (r.hops, r.latency, r.nodes))

    def _record(self, ctx: WindowContext, p: Proposal, trigger: str, event: CongestionEvent | None,
                evals: Sequence[CandidateEvaluation], current: CandidateEvaluation,
                chosen: CandidateEvaluation, applied: bool, reason: str, u_after: float | None,
                old_route: Route) -> RerouteDecision:
        d = RerouteDecision(
            decision_id=next(self._ids), policy=self.name, window=ctx.index, operation_id=p.operation_id,
            operation_label=p.label, source_qpu=p.qpus[0], destination_qpu=p.qpus[-1], old_route=old_route.short,
            trigger=trigger, trigger_resource=event.resource if event else None,
            trigger_event_id=event.event_id if event else None,
            utilization_before=event.utilization if event else None,
            route_utilization_before=current.max_utilization,
            candidate_routes=[e.route.short for e in evals], candidate_costs=[e.to_dict() for e in evals],
            selected_route=chosen.route.short, utilization_after=u_after,
            route_utilization_after=chosen.max_utilization, cost_before=current.cost, cost_after=chosen.cost,
            applied=applied, reason=reason)
        ctx.decisions.append(d)
        return d

    def _detect(self, ctx: WindowContext, seen: set[str]) -> list[CongestionEvent]:
        events = ctx.detector.detect(ctx.ledger, ctx.pending_reservations(), ctx.index)
        for e in events:
            if e.resource not in seen:
                seen.add(e.resource)
                ctx.events.append(e)
                log_event(LOG, logging.WARNING,
                          f"{e.resource} projected utilization = {e.utilization:.2f} ({e.level.value}) "
                          f"window {ctx.index}, pending ops {e.affected_operations}",
                          "congestion_detected", resource=e.resource, utilization=e.utilization,
                          window=ctx.index, affected=e.affected_operations)
        return events


class StaticPolicy(RoutingPolicy):
    """Baseline A: static shortest-path routing; congestion is only observed, never acted upon."""

    name = "static"
    allows_alternatives = False

    def on_congestion(self, ctx: WindowContext) -> None:
        for e in self._detect(ctx, set()):
            e.action = "none (static routing)"


class GlobalReroutePolicy(RoutingPolicy):
    """Baseline B: on any trigger, re-route *every* pending remote operation of the window."""

    name = "global"
    allows_alternatives = True

    def on_congestion(self, ctx: WindowContext) -> None:
        seen: set[str] = set()
        events = self._detect(ctx, seen)
        if not events:
            return
        remote = ctx.remote_proposals()
        LOG.info(f"Global reroute triggered in window {ctx.index}: reconsidering {len(remote)} remote operations")
        for p in remote:
            ctx.withdraw(p)
        trigger_desc = ", ".join(e.resource for e in events)
        for p in sorted(remote, key=lambda x: (x.ready, -x.priority, x.operation_id)):  # same priority rule as commit
            ctx.reconsidered.add(p.operation_id)
            old = p.route
            evals = ctx.objective.evaluate(p.operation_id, p.gate_type, self.candidates(ctx, p), p.start, ctx.ledger,
                                           reference=old)
            current = next(e for e in evals if e.route.nodes == old.nodes)
            best = RouteObjective.best_feasible(evals) or current
            ctx.set_route(p, best.route)
            if best.route.nodes != old.nodes:
                p.reroute_count += 1
                self._record(ctx, p, "global", None, evals, current, best, True,
                             f"Global rerouting (triggered by congestion on {trigger_desc}) re-placed every pending "
                             f"remote operation; this operation's minimum-cost feasible route changed "
                             f"(objective {current.cost:.3f} -> {best.cost:.3f}).", None, old)
        for e in events:
            e.action = f"global reroute of {len(remote)} pending remote operation(s)"
        self._detect(ctx, seen)


class SelectiveReroutePolicy(RoutingPolicy):
    """Baseline C / SCQR: selectively reroute only operations that consume congested resources."""

    name = "scqr"
    allows_alternatives = True

    def on_congestion(self, ctx: WindowContext) -> None:
        seen: set[str] = set()
        events = self._detect(ctx, seen)
        rejected: set[tuple[int, str]] = set()
        for _ in range(self.cfg.max_iterations_per_window):
            triggered = sorted((e for e in events if ctx.detector.model.triggers(e.utilization)),
                               key=lambda e: (-e.utilization, e.resource))
            if not triggered:
                break
            best = None  # (gain, event, proposal, current, alt, evals)
            for event in triggered:
                for oid in event.affected_operations:
                    p = ctx.proposals.get(oid)
                    if p is None or not p.is_routable or p.reroute_count >= self.cfg.max_reroutes_per_op:
                        continue
                    ctx.reconsidered.add(oid)
                    evals = ctx.objective.evaluate(oid, p.gate_type, self.candidates(ctx, p, event.resource),
                                                   p.start, ctx.ledger, reference=p.route)
                    current = next(e for e in evals if e.route.nodes == p.route.nodes)
                    alt = RouteObjective.best_feasible([e for e in evals if e.route.nodes != p.route.nodes])
                    gain = current.cost - alt.cost if alt is not None else -math.inf
                    if alt is not None and gain >= self.cfg.min_improvement - EPS:
                        # largest gain wins; on (near-)equal gains detour the least critical operation
                        # (smallest DAG bottom level) so critical-path operations keep the fast route
                        if best is None or gain > best[0] + EPS or (
                                abs(gain - best[0]) <= EPS and p.priority < best[2].priority):
                            best = (gain, event, p, current, alt, evals)
                    elif (oid, event.resource) not in rejected:
                        rejected.add((oid, event.resource))
                        self._record(ctx, p, "congestion", event, evals, current, alt or current, False,
                                     self._rejection_reason(current, alt, evals), None, p.route)
            if best is None:
                for e in triggered:
                    if e.action == "detected":
                        e.action = "kept: no feasible alternative improved the SCQR objective"
                break
            gain, event, p, current, alt, evals = best
            old = p.route
            # Steps 7-9: release old tentative reservation, place new one, recompute utilization
            ctx.set_route(p, alt.route)
            p.reroute_count += 1
            u_after = ctx.detector.model.utilization(ctx.ledger, event.resource, event.time_start, event.time_end)
            if math.isinf(current.max_utilization):
                reason = (f"The operation was selectively rerouted because its route is unavailable "
                          f"({current.bottleneck} has zero capacity) and the alternative is feasible "
                          f"(objective {alt.cost:.3f}); other pending operations were left unchanged.")
            else:
                reason = (f"The operation was selectively rerouted because the alternative was feasible and "
                          f"reduced the SCQR objective from {current.cost:.3f} to {alt.cost:.3f} (improvement "
                          f"{gain:.3f} >= {self.cfg.min_improvement:g}); other pending operations were left "
                          f"unchanged.")
            self._record(ctx, p, "congestion", event, evals, current, alt, True, reason, u_after, old)
            event.action = f"rerouted operation {p.operation_id}" if event.action == "detected" else \
                event.action + f", {p.operation_id}"
            log_event(LOG, logging.INFO,
                      f"Operation {p.operation_id} rerouted {old.short} -> {alt.route.short}; "
                      f"{event.resource} utilization {event.utilization:.2f} -> {u_after:.2f}",
                      "rerouted", operation_id=p.operation_id, old_route=old.short, new_route=alt.route.short,
                      resource=event.resource, before=event.utilization, after=u_after)
            events = self._detect(ctx, seen)  # Step 9: recompute utilization on the updated state

    @staticmethod
    def _rejection_reason(current: CandidateEvaluation, alt: CandidateEvaluation | None,
                          evals: Sequence[CandidateEvaluation]) -> str:
        others = [e for e in evals if e.route.nodes != current.route.nodes]
        if not others:
            return "Kept on its route: no alternative route exists between these QPUs."
        if alt is None:
            reasons = "; ".join(f"{e.route.short}: {e.reason}" for e in others)
            return f"Kept on its route: every alternative is infeasible ({reasons})."
        return (f"Kept on its route: the best feasible alternative {alt.route.short} has objective "
                f"{alt.cost:.3f}, not better than the current {current.cost:.3f} by the required margin "
                f"(max utilization {alt.max_utilization:.2f} vs {current.max_utilization:.2f}).")


def make_policy(cfg: SCQRAlgorithmConfig) -> RoutingPolicy:
    name = cfg.policy_name
    if name == "static":
        return StaticPolicy(cfg)
    if name == "global":
        return GlobalReroutePolicy(cfg)
    return SelectiveReroutePolicy(cfg)

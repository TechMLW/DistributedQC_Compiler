"""SCQR route objective.

For an operation and a set of candidate routes starting at the same time, each
candidate ``r`` gets

    J(r) = w_c * U_max(r) + w_l * L(r) + w_h * H(r) + w_e * E(r) + w_t * T(r)

* ``U_max`` - highest projected utilization over every resource the candidate
  would use (committed + other pending demand + this operation's demand);
* ``L``     - relative extra latency ``(lat(r) - min_lat) / max(min_lat, 1)``;
* ``H``     - extra hops over the topology's shortest hop distance;
* ``E``     - relative fidelity loss ``(F_best - F(r)) / F_best``;
* ``T``     - execution-time impact ``(completion(r) - min_completion) / max(min_dur, 1)``
  where ``completion = start + wait(r) + dur(r)`` and ``wait(r)`` is the time the
  candidate would have to wait until it fits within capacity (0 if it fits now).
  This lets the objective weigh *detouring now* against *waiting for the
  congested resource* (deferral). The wait is computed for the reference
  (current) route only - infeasible alternatives can never be selected, so
  their wait would not change any decision; they are scored with ``wait = 0``
  and marked infeasible.

References (``min_lat``, ``F_best``, ``min_dur``, ``min_completion``) are taken
over the evaluated set, so the current route and its alternatives are scored on
the same scale.

Feasibility at ``start``:

* *absolute* (commit phase, deferral): no resource would exceed utilization 1.0;
* *relative to the current route* (projected rerouting, ``reference`` given):
  no resource may exceed 1.0 unless it is already at least that overloaded
  with the current route - i.e. a reroute must not create or worsen an
  overload. Overloads that rerouting cannot avoid (typically the endpoint
  communication qubits, shared by every candidate) are left to the commit
  phase, where the ledger enforces absolute capacity and defers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from scqr.algorithm.congestion import UtilizationModel
from scqr.config import ObjectiveWeights
from scqr.hardware.topology import NetworkTopology
from scqr.resources.demand import DemandModel, ResourceDemand
from scqr.resources.ledger import ReservationLedger
from scqr.routing.routes import Route, route_extra_hops

_CAP = 10.0  # caps unbounded terms (infinite utilization / waits) so costs stay comparable


@dataclass
class CandidateEvaluation:
    route: Route
    feasible: bool
    max_utilization: float
    bottleneck: str
    resource_utilization: dict[str, float]
    latency_term: float
    hops_term: float
    error_term: float
    time_term: float
    duration: float
    wait: float
    cost: float
    reason: str = ""
    demands: list[ResourceDemand] = field(default_factory=list, repr=False)

    def to_dict(self) -> dict:
        return {"route": self.route.short, "feasible": self.feasible, "cost": round(self.cost, 6),
                "max_utilization": round(self.max_utilization, 6), "bottleneck": self.bottleneck,
                "latency_term": round(self.latency_term, 6), "hops_term": self.hops_term,
                "error_term": round(self.error_term, 6), "time_term": round(self.time_term, 6),
                "duration": self.duration, "wait": self.wait, "reason": self.reason}


class RouteObjective:
    def __init__(self, weights: ObjectiveWeights, model: UtilizationModel, demand_model: DemandModel,
                 topology: NetworkTopology) -> None:
        self.w = weights
        self.model = model
        self.demand_model = demand_model
        self.topology = topology

    def evaluate(self, op_id: int, gate_type: str, routes: Sequence[Route], start: float,
                 ledger: ReservationLedger, include_tentative: bool = True,
                 reference: Route | None = None) -> list[CandidateEvaluation]:
        """Score ``routes`` for operation ``op_id`` starting at ``start``.

        The operation's own current reservations are excluded, so its present
        route is scored as if it were being placed afresh (fair comparison).
        ``include_tentative`` selects projected (True) or committed-only (False)
        utilization; ``reference`` (the current route) switches feasibility to
        the relative rule described in the module docstring.
        """
        if not routes:
            return []
        prepared = []
        for r in routes:
            demands, timing = self.demand_model.remote_demands(op_id, gate_type, r, start)
            prepared.append((r, demands, timing.total))
        min_lat = min(r.latency for r, _, _ in prepared)
        best_f = max(r.fidelity for r, _, _ in prepared)
        min_dur = min(d for _, _, d in prepared)
        exclude = (op_id,)
        peaks = [self._peaks(d, ledger, include_tentative, exclude) for _, d, _ in prepared]
        if reference is not None:
            ref = next((pk for (r, _, _), pk in zip(prepared, peaks) if r.nodes == reference.nodes), None)
            if ref is None:
                ref_demands, _ = self.demand_model.remote_demands(op_id, gate_type, reference, start)
                ref = self._peaks(ref_demands, ledger, include_tentative, exclude)
            feasible_now = [all(u <= 1.0 + 1e-9 or u <= ref.get(res, -math.inf) + 1e-9 for res, u in pk.items())
                            for pk in peaks]
        else:
            feasible_now = [all(u <= 1.0 + 1e-9 for u in pk.values()) for pk in peaks]
        waits = [self._wait(op_id, gate_type, r, start, ledger, include_tentative)
                 if (not ok and reference is not None and r.nodes == reference.nodes) else 0.0
                 for (r, _, _), ok in zip(prepared, feasible_now)]
        min_completion = min(w + d for w, (_, _, d) in zip(waits, prepared))
        out = []
        for (r, demands, dur), feasible, wait in zip(prepared, feasible_now, waits):
            util: dict[str, float] = {}
            for d in demands:
                same = sum(o.demand for o in demands if o is not d and o.resource_id == d.resource_id
                           and o.start_time < d.end_time and d.start_time < o.end_time)
                u = self.model.utilization(ledger, d.resource_id, d.start_time, d.end_time, d.demand + same,
                                           include_tentative, exclude)
                util[d.resource_id] = max(util.get(d.resource_id, 0.0), u)
            bottleneck = max(util, key=lambda k: (util[k], k))
            u_max = util[bottleneck]
            lat = (r.latency - min_lat) / max(min_lat, 1.0)
            hops = route_extra_hops(r, self.topology)
            err = (best_f - r.fidelity) / best_f if best_f > 0 else 0.0
            tim = min((wait + dur - min_completion) / max(min_dur, 1.0), _CAP)
            cost = (self.w.congestion * min(u_max, _CAP) + self.w.latency * lat + self.w.hops * hops
                    + self.w.error * err + self.w.time * tim)
            reason = "" if feasible else f"would exceed capacity on {bottleneck} (U={u_max:.2f})"
            out.append(CandidateEvaluation(r, feasible, u_max, bottleneck, util, lat, hops, err, tim, dur, wait,
                                           cost, reason, demands))
        return out

    @staticmethod
    def _peaks(demands: Sequence[ResourceDemand], ledger: ReservationLedger, include_tentative: bool,
               exclude: tuple[int, ...]) -> dict[str, float]:
        """Peak utilization per resource if ``demands`` were added (same-operation demands summed)."""
        out: dict[str, float] = {}
        for d in demands:
            same = sum(o.demand for o in demands if o is not d and o.resource_id == d.resource_id
                       and o.start_time < d.end_time and d.start_time < o.end_time)
            u = ledger.peak(d.resource_id, d.start_time, d.end_time, d.demand + same, include_tentative,
                            exclude).utilization
            out[d.resource_id] = max(out.get(d.resource_id, 0.0), u)
        return out

    def _wait(self, op_id: int, gate_type: str, route: Route, start: float, ledger: ReservationLedger,
              include_tentative: bool) -> float:
        """Earliest delay after which ``route`` fits (scanning times at which demand decreases)."""
        demands, _ = self.demand_model.remote_demands(op_id, gate_type, route, start)
        resources = {d.resource_id for d in demands}
        for t in ledger.next_release_times(resources, start, include_tentative=include_tentative,
                                           exclude_ops=(op_id,)):
            shifted = [d.shifted(t - start) for d in demands]
            if ledger.fits(shifted, include_tentative=include_tentative, exclude_ops=(op_id,)):
                return t - start
        return math.inf

    @staticmethod
    def best_feasible(evals: Sequence[CandidateEvaluation]) -> CandidateEvaluation | None:
        feasible = [e for e in evals if e.feasible]
        if not feasible:
            return None
        # rounding makes ties (equal cost up to float noise) resolve deterministically by hops/latency/nodes
        return min(feasible, key=lambda e: (round(e.cost, 9), e.route.hops, e.route.latency, e.route.nodes))

"""Selective repartitioning (optional, independently switchable).

Repartitioning never reshuffles the whole system. After each scheduling window:

1.  a resource becomes a *congested region* when it triggered congestion in
    ``persistence_windows`` consecutive windows;
2.  candidate movable logical qubits are the qubits of operations that
    contributed to the region's congestion events;
3.  only QPUs with a free physical qubit are considered (capacity respected);
4.  the future communication cost of a candidate is estimated over the
    remaining (unscheduled) two-qubit operations:

        cost(q at X) = sum_{ops (q, p)} pair_cost(X, QPU(p))
        pair_cost(X, Y) = 0 if X == Y else hops(X, Y) * (1 + mean utilization of the
                          resources on the shortest X->Y route over the last window)

5.  the congestion after the move is estimated by the same expression with
    ``q`` placed on the target;
6.  net gain = cost_before - cost_after - move_cost_weight * hops(source, target);
7.  at most ``max_moves_per_event`` moves with gain >= ``min_gain`` are made;
8.  the planner then schedules a MOVE (state teleportation) operation, updates
    the logical -> physical mapping and schedules later operations of the
    moved qubit after the move (rescheduling of affected operations);
9.  the decision is recorded as a :class:`RepartitionEvent`.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from scqr.algorithm.congestion import CongestionEvent, UtilizationModel
from scqr.circuit.operations import Operation
from scqr.config import RepartitionConfig
from scqr.hardware.topology import NetworkTopology
from scqr.mapping.mapping import QubitMapping
from scqr.resources.demand import comm_resource, link_resource
from scqr.resources.ledger import ReservationLedger
from scqr.routing.routes import RouteGenerator


@dataclass
class MoveCandidate:
    logical_qubit: int
    source_qpu: int
    target_qpu: int
    cost_before: float
    cost_after: float
    move_cost: float

    @property
    def gain(self) -> float:
        return self.cost_before - self.cost_after - self.move_cost

    def to_dict(self) -> dict:
        return {**vars(self), "gain": self.gain}


@dataclass
class RepartitionEvent:
    event_id: int
    window: int
    region: list[str]
    trigger_events: list[int]
    candidates: list[MoveCandidate]
    selected: list[MoveCandidate]
    move_operation_ids: list[int] = field(default_factory=list)
    mapping_changes: list[dict] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict:
        return {"event_id": self.event_id, "window": self.window, "region": self.region,
                "trigger_events": self.trigger_events,
                "candidates": [c.to_dict() for c in self.candidates],
                "selected": [c.to_dict() for c in self.selected],
                "move_operation_ids": self.move_operation_ids, "mapping_changes": self.mapping_changes,
                "reason": self.reason}


class SelectiveRepartitioner:
    def __init__(self, cfg: RepartitionConfig, topology: NetworkTopology, route_gen: RouteGenerator,
                 model: UtilizationModel) -> None:
        self.cfg = cfg
        self.topology = topology
        self.route_gen = route_gen
        self.model = model
        self._streak: dict[str, int] = {}
        self._recent: dict[str, list[CongestionEvent]] = {}
        self._ids = itertools.count()

    def observe(self, events: Sequence[CongestionEvent]) -> list[str]:
        """Update per-resource congestion streaks; return resources forming a congested region."""
        hit = {e.resource for e in events if self.model.triggers(e.utilization)}
        for r in list(self._streak):
            if r not in hit:
                self._streak.pop(r)
                self._recent.pop(r, None)
        for e in events:
            if e.resource in hit:
                self._recent.setdefault(e.resource, []).append(e)
        for r in hit:
            self._streak[r] = self._streak.get(r, 0) + 1
        return sorted(r for r, n in self._streak.items() if n >= self.cfg.persistence_windows)

    def _pair_cost(self, x: int, y: int, util: dict[str, float]) -> float:
        if x == y:
            return 0.0
        route = self.route_gen.shortest(x, y, "hops")
        resources = [link_resource(a, b) for a, b in route.links] + [comm_resource(n) for n in route.nodes]
        penalty = sum(util.get(r, 0.0) for r in resources) / len(resources)
        return route.hops * (1.0 + penalty)

    def propose(self, window: int, region: list[str], mapping: QubitMapping, operations: dict[int, Operation],
                remaining: Iterable[int], ledger: ReservationLedger, t0: float, t1: float
                ) -> RepartitionEvent | None:
        if not region:
            return None
        trigger_events = [e for r in region for e in self._recent.get(r, [])]
        involved: dict[int, int] = {}
        for e in trigger_events:
            for oid in e.affected_operations:
                op = operations.get(oid)
                if op is None:
                    continue
                for q in op.logical_qubits:
                    involved[q] = involved.get(q, 0) + 1
        remaining_ops = [operations[o] for o in remaining if operations[o].requires_interaction]
        if self.cfg.lookahead_operations is not None:
            remaining_ops = remaining_ops[: self.cfg.lookahead_operations]
        future: dict[int, list[int]] = {}
        for op in remaining_ops:
            a, b = op.logical_qubits
            future.setdefault(a, []).append(b)
            future.setdefault(b, []).append(a)
        cands_q = sorted((q for q in involved if q in future), key=lambda q: (-len(future[q]), -involved[q], q))
        cands_q = cands_q[: self.cfg.candidate_limit]

        util = {r: ledger.peak(r, t0, max(t1, t0 + 1e-9), include_tentative=False).utilization
                for r in ledger.resources if not r.startswith("gate:")}
        candidates: list[MoveCandidate] = []
        for q in cands_q:
            src = mapping.qpu_of(q)
            before = sum(self._pair_cost(src, mapping.qpu_of(p), util) for p in future[q])
            for tgt in sorted(self.topology.qpus):
                if tgt == src or not mapping.available_qubits(tgt):
                    continue
                after = sum(self._pair_cost(tgt, mapping.qpu_of(p), util) for p in future[q])
                move_cost = self.cfg.move_cost_weight * self.topology.hop_distance(src, tgt)
                candidates.append(MoveCandidate(q, src, tgt, before, after, move_cost))
        selected: list[MoveCandidate] = []
        used_q: set[int] = set()
        reserved_slots: dict[int, int] = {}
        for c in sorted(candidates, key=lambda c: (-c.gain, c.logical_qubit, c.target_qpu)):
            if len(selected) >= self.cfg.max_moves_per_event or c.gain < self.cfg.min_gain:
                break
            free = len(mapping.available_qubits(c.target_qpu)) - reserved_slots.get(c.target_qpu, 0)
            if c.logical_qubit in used_q or free <= 0:
                continue
            selected.append(c)
            used_q.add(c.logical_qubit)
            reserved_slots[c.target_qpu] = reserved_slots.get(c.target_qpu, 0) + 1
        for r in region:  # the region has been handled; it must persist again before another move
            self._streak.pop(r, None)
            self._recent.pop(r, None)
        if not candidates:
            reason = "no movable candidate: no involved qubit has future interactions or no QPU has free capacity"
        elif not selected:
            best = max(candidates, key=lambda c: c.gain)
            reason = (f"no move made: best candidate q{best.logical_qubit} QPU{best.source_qpu}->QPU{best.target_qpu} "
                      f"has net gain {best.gain:.3f} < min_gain {self.cfg.min_gain:g}")
        else:
            reason = "; ".join(f"move q{c.logical_qubit} QPU{c.source_qpu}->QPU{c.target_qpu}: future cost "
                               f"{c.cost_before:.2f} -> {c.cost_after:.2f}, move cost {c.move_cost:.2f}, "
                               f"net gain {c.gain:.2f}" for c in selected)
        return RepartitionEvent(next(self._ids), window, list(region), [e.event_id for e in trigger_events],
                                candidates, selected, reason=reason)

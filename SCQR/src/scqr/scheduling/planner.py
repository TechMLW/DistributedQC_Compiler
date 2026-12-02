"""Time-aware, resource-aware planner (the SCQR execution-plan builder).

The planner walks the operation DAG one *scheduling window* (ASAP dependency
layer) at a time. For each window:

1. **Proposal** - every operation gets a ready time (latest predecessor end /
   qubit availability) and a tentative placement: local operations on their
   QPU's gate slots, remote operations on the initial (shortest) route.
2. **Congestion detection + policy** - the routing policy inspects projected
   utilization of the pending proposals and may change routes (static: no;
   global: all; SCQR: only affected operations).
3. **Commit** - proposals are committed in (ready, id) order. The ledger
   refuses commits that exceed capacity; such an operation is rerouted to a
   feasible alternative (policies that allow it) or **deferred**.
4. **Deferred queue** - deferred operations are retried at each later time at
   which committed demand on their resources decreases, until they fit.
5. **Selective repartitioning** (optional) - a persistent congested region may
   trigger a small number of qubit moves (teleportations).

Windows only constrain the *processing order*; actual start times are
continuous and come from dependencies and resource availability, so
operations of different windows may overlap in time.
"""

from __future__ import annotations

import itertools
import logging
import time as _time
from dataclasses import dataclass, field

from scqr.algorithm.congestion import CongestionDetector, CongestionEvent, UtilizationModel
from scqr.algorithm.objective import RouteObjective
from scqr.algorithm.repartitioning import MoveCandidate, RepartitionEvent, SelectiveRepartitioner
from scqr.algorithm.rerouting import RerouteDecision, RoutingPolicy
from scqr.circuit.dag import OperationDAG
from scqr.circuit.operations import OperationKind, OperationStatus
from scqr.config import SCQRConfig
from scqr.errors import SchedulingError, ValidationError
from scqr.hardware.dynamics import NetworkDynamics, merge_windows
from scqr.hardware.topology import NetworkTopology, PhysicalQubit
from scqr.logging_utils import get_logger, log_event
from scqr.mapping.mapping import QubitMapping
from scqr.resources.demand import DemandModel, resource_kind
from scqr.resources.durations import DurationModel
from scqr.resources.ledger import EPS, CapacityProfile, CapacityWindowSpec, ReservationLedger
from scqr.routing.routes import Route, RouteGenerator
from scqr.scheduling.plan import ExecutionKind, ExecutionPlan, ScheduledOperation
from scqr.scheduling.window import Proposal, WindowContext
from scqr.timing import StageTimer

LOG = get_logger("scheduling.planner")


def build_ledger(demand_model: DemandModel, topology: NetworkTopology,
                 dynamics: NetworkDynamics | None = None) -> ReservationLedger:
    """Ledger with capacity profiles: link capacity windows from the topology and from network dynamics
    (outages = capacity 0) are merged into non-overlapping segments."""
    caps: dict[str, CapacityProfile] = {}
    for r in demand_model.all_resources():
        base = demand_model.base_capacity(r)
        windows: list[CapacityWindowSpec] = []
        if resource_kind(r) == "link":
            a, b = (int(x) for x in r.split(":", 1)[1].split("-"))
            static = [(w.start, w.end, w.capacity) for w in topology.link(a, b).capacity_windows]
            dyn = dynamics.capacity_windows(a, b) if dynamics is not None else []
            windows = [CapacityWindowSpec(s, e, c) for s, e, c in merge_windows(base, static, dyn)]
        caps[r] = CapacityProfile(base, windows)
    return ReservationLedger(caps)


@dataclass
class DeferralRecord:
    operation_id: int
    label: str
    window: int
    ready: float
    start: float
    retries: int
    blocking: str
    route: str | None

    @property
    def defer_duration(self) -> float:
        return self.start - self.ready

    def to_dict(self) -> dict:
        return {**vars(self), "defer_duration": self.defer_duration}


@dataclass
class WindowSummary:
    index: int
    operation_ids: list[int]
    remote: int
    local: int
    sync: int
    start: float
    end: float
    congestion_events: int
    reroutes: int
    deferrals: int
    moves: int = 0

    def to_dict(self) -> dict:
        return dict(vars(self))


@dataclass
class PlanningOutcome:
    plan: ExecutionPlan
    ledger: ReservationLedger
    congestion_events: list[CongestionEvent]
    decisions: list[RerouteDecision]
    deferrals: list[DeferralRecord]
    repartition_events: list[RepartitionEvent]
    windows: list[WindowSummary]
    final_mapping: QubitMapping
    reconsidered: set[int]
    max_queue_length: int
    detection_seconds: float = 0.0
    route_cache: dict = field(default_factory=dict)

    @property
    def reroutes(self) -> list[RerouteDecision]:
        return [d for d in self.decisions if d.applied]


class _TimedDetector(CongestionDetector):
    """Detector that accumulates its own wall-clock time (separates detection from rerouting cost)."""

    def __init__(self, model: UtilizationModel) -> None:
        super().__init__(model)
        self.seconds = 0.0

    def detect(self, *args, **kwargs):  # type: ignore[override]
        t = _time.perf_counter()
        try:
            return super().detect(*args, **kwargs)
        finally:
            self.seconds += _time.perf_counter() - t


class Planner:
    def __init__(self, cfg: SCQRConfig, topology: NetworkTopology, dag: OperationDAG,
                 initial_mapping: QubitMapping, route_gen: RouteGenerator, policy: RoutingPolicy,
                 timer: StageTimer | None = None, dynamics: NetworkDynamics | None = None,
                 ledger: ReservationLedger | None = None, release_time: float = 0.0,
                 move_id_start: int | None = None) -> None:
        """``ledger`` may be shared between planners (streaming jobs); ``release_time`` is the earliest
        start of any operation (job admission time)."""
        self.cfg = cfg
        self.topology = topology
        self.dag = dag
        self.route_gen = route_gen
        self.policy = policy
        self.timer = timer or StageTimer()
        self.initial_mapping = initial_mapping
        self.mapping = initial_mapping.copy()
        self.mapping.changes = []
        self.dynamics = dynamics
        self.release_time = release_time
        self.demand_model = DemandModel(topology, cfg.timing, dynamics)
        self.durations = DurationModel(cfg.timing)
        self.model = UtilizationModel(cfg.congestion)
        self.detector = _TimedDetector(self.model)
        self.objective = RouteObjective(cfg.scqr.objective, self.model, self.demand_model, topology)
        self.ledger = ledger if ledger is not None else build_ledger(self.demand_model, topology, dynamics)
        self.repartitioner = (SelectiveRepartitioner(cfg.repartition, topology, route_gen, self.model)
                              if cfg.scqr.repartitioning else None)
        self._end: dict[int, float] = {}
        self._qubit_free: dict[int, float] = {}
        self._slot_free: dict[PhysicalQubit, float] = {}
        self._clbit_source: dict[int, tuple[int, float]] = {}  # clbit -> (QPU that measured it, time)
        self._seq = itertools.count()
        self._move_ids = itertools.count(move_id_start if move_id_start is not None
                                         else max(dag.operations, default=-1) + 1)
        self.scheduled: dict[int, ScheduledOperation] = {}
        self.events: list[CongestionEvent] = []
        self.decisions: list[RerouteDecision] = []
        self.deferrals: list[DeferralRecord] = []
        self.repartition_events: list[RepartitionEvent] = []
        self.windows: list[WindowSummary] = []
        self.reconsidered: set[int] = set()

    # ================================================================== public
    def plan(self) -> PlanningOutcome:
        layers = self.dag.layers()
        for w, layer in enumerate(layers):
            ctx = WindowContext(w, self.ledger, self.demand_model, self.route_gen, self.detector, self.objective, {})
            with self.timer.stage("scheduling"):
                ctx.proposals = self._propose(w, layer)
            det0, t0 = self.detector.seconds, _time.perf_counter()
            self.policy.on_congestion(ctx)
            policy_s = _time.perf_counter() - t0
            det_s = self.detector.seconds - det0
            self.timer.add("congestion_analysis", det_s)
            self.timer.add("rerouting", max(0.0, policy_s - det_s))
            with self.timer.stage("scheduling"):
                n_def = self._commit_window(ctx)
            self.events.extend(ctx.events)
            self.decisions.extend(ctx.decisions)
            self.reconsidered |= ctx.reconsidered
            ids = sorted(ctx.proposals)
            summary = WindowSummary(
                w, ids, sum(p.kind is ExecutionKind.REMOTE for p in ctx.proposals.values()),
                sum(p.kind is ExecutionKind.LOCAL for p in ctx.proposals.values()),
                sum(p.kind is ExecutionKind.SYNC for p in ctx.proposals.values()),
                min(self.scheduled[i].start for i in ids), max(self.scheduled[i].end for i in ids),
                len(ctx.events), sum(d.applied for d in ctx.decisions), n_def)
            if self.repartitioner is not None:
                with self.timer.stage("repartitioning"):
                    summary.moves = self._maybe_repartition(ctx, layers[w + 1:], summary)
            self.windows.append(summary)
        return self._finish()

    # =============================================================== proposals
    def _ready_time(self, op) -> float:
        times = [self.release_time] + [self._end[p] for p in op.predecessors]
        times += [self._qubit_free.get(q, 0.0) for q in op.logical_qubits]
        # dynamic circuits: every QPU executing a conditional operation must first receive the
        # measured condition bits over the classical network (shortest-latency path)
        for c in op.condition_clbits:
            if c in self._clbit_source:
                src_qpu, written_at = self._clbit_source[c]
                for q in op.logical_qubits:
                    times.append(written_at + self.topology.latency_distance(src_qpu, self.mapping.qpu_of(q))
                                 + (self.cfg.timing.classical_processing if self.mapping.qpu_of(q) != src_qpu
                                    else 0.0))
        return max(times, default=0.0)

    def _propose(self, w: int, layer: list[int]) -> dict[int, Proposal]:
        out: dict[int, Proposal] = {}
        for oid in layer:
            out[oid] = self._propose_one(oid)
            out[oid].priority = self.dag.bottom_level[oid]
        return out

    def _propose_one(self, oid: int) -> Proposal:
        op = self.dag.operations[oid]
        ready = self._ready_time(op)
        qpus = tuple(self.mapping.qpu_of(q) for q in op.logical_qubits)
        if op.kind is OperationKind.BARRIER:
            return Proposal(oid, op.label, op.gate_type, ExecutionKind.SYNC, op.logical_qubits,
                            tuple(sorted(set(qpus))), ready, ready, 0.0)
        if op.requires_interaction and qpus[0] != qpus[1]:
            route = self.route_gen.shortest(qpus[0], qpus[1])
            p = Proposal(oid, op.label, op.gate_type, ExecutionKind.REMOTE, op.logical_qubits, qpus, ready,
                         ready, 0.0, initial_route=route)
            demands, timing = self.demand_model.remote_demands(oid, op.gate_type, route, ready)
            p.route, p.timing, p.demands, p.duration = route, timing, demands, timing.total
            p.reservations = self.ledger.add_tentative(demands, route=route.short)
            LOG.info(f"Operation {oid} {op.label}: mapped "
                     + ", ".join(f"q{q}->QPU{qp}" for q, qp in zip(op.logical_qubits, qpus))
                     + f"; candidate route selected: {route.short}")
            return p
        if len(set(qpus)) != 1:  # pragma: no cover - multi-qubit non-barrier ops are 2-qubit gates
            raise SchedulingError(f"operation {oid} spans QPUs {qpus} but is not a communication gate")
        duration = self.durations.local_duration(op)
        p = Proposal(oid, op.label, op.gate_type, ExecutionKind.LOCAL, op.logical_qubits, (qpus[0],), ready,
                     ready, duration)
        p.demands = self.demand_model.local_demands(oid, qpus[0], ready, duration)
        p.reservations = self.ledger.add_tentative(p.demands)
        return p

    # ================================================================== commit
    def _commit_window(self, ctx: WindowContext) -> int:
        queue: list[tuple[Proposal, str]] = []
        # list-scheduling priority: earlier ready first, then more critical (larger bottom level) first
        for p in sorted(ctx.proposals.values(), key=lambda x: (x.ready, -x.priority, x.operation_id)):
            if p.kind is ExecutionKind.SYNC:
                self._finalize(p, ctx.index)
                continue
            if self.ledger.fits(p.demands, include_tentative=False):
                self.ledger.commit(p.reservations)
                self._finalize(p, ctx.index)
                continue
            blocking = self._blocking(p)
            if p.is_routable and self._may_use_alternatives() and self._capacity_reroute(ctx, p, blocking):
                self._finalize(p, ctx.index)
                continue
            ctx.withdraw(p)
            queue.append((p, blocking))
            log_event(LOG, logging.WARNING,
                      f"Operation {p.operation_id} deferred: {blocking}; no feasible placement at t={p.ready:g}",
                      "deferred", operation_id=p.operation_id, blocking=blocking, ready=p.ready)
        for p, blocking in queue:  # FIFO retry of deferred operations
            self._schedule_deferred(ctx, p, blocking)
            s = self.scheduled[p.operation_id]
            for e in ctx.events:
                if p.operation_id in e.affected_operations:
                    e.action += f"; operation {p.operation_id} deferred to t={s.start:g}"
        return len(queue)

    def _may_use_alternatives(self) -> bool:
        return self.policy.allows_alternatives and self.cfg.scqr.capacity_policy == "reroute_then_defer"

    def _blocking(self, p: Proposal) -> str:
        worst = None
        for d in p.demands:
            s = self.ledger.peak(d.resource_id, d.start_time, d.end_time, d.demand, include_tentative=False)
            if worst is None or s.utilization > worst[1].utilization:
                worst = (d.resource_id, s)
        if worst is None:
            return "no resources"
        r, s = worst
        return f"{r} would reach utilization {s.utilization:.2f} (demand {s.demand:g}/{s.capacity:g})"

    def _capacity_reroute(self, ctx: WindowContext, p: Proposal, blocking: str) -> bool:
        evals = self.objective.evaluate(p.operation_id, p.gate_type, self.policy.candidates(ctx, p), p.start,
                                        self.ledger, include_tentative=False)
        best = RouteObjective.best_feasible(evals)
        if best is None:
            return False
        current = next(e for e in evals if e.route.nodes == p.route.nodes)
        old = p.route
        ctx.set_route(p, best.route)
        self.ledger.commit(p.reservations)
        p.reroute_count += 1
        self.reconsidered.add(p.operation_id)
        d = self.policy._record(
            ctx, p, "capacity", None, evals, current, best, True,
            f"The proposed route would violate capacity ({blocking}); the operation was rerouted to the "
            f"lowest-cost feasible alternative instead of exceeding capacity.", None, old)
        LOG.info(f"Operation {p.operation_id} rerouted for capacity: {old.short} -> {best.route.short}")
        return d.applied

    def _schedule_deferred(self, ctx: WindowContext, p: Proposal, blocking: str) -> None:
        routable = p.is_routable
        if routable:
            routes = self.policy.candidates(ctx, p) if self._may_use_alternatives() else [p.initial_route or p.route]
            resources = {d.resource_id for r in routes
                         for d in self.demand_model.remote_demands(p.operation_id, p.gate_type, r, p.ready)[0]}
        else:
            resources = {d.resource_id for d in p.demands}
        times = [p.ready] + self.ledger.next_release_times(resources, p.ready)
        retries = 0
        for t in times:
            retries += 1
            if retries > self.cfg.scqr.max_defer_retries:
                break
            if routable:
                evals = self.objective.evaluate(p.operation_id, p.gate_type, routes, t, self.ledger,
                                                include_tentative=False)
                best = RouteObjective.best_feasible(evals)
                if best is None:
                    continue
                old = p.route
                ctx.set_route(p, best.route, start=t)
                if old is not None and best.route.nodes != old.nodes:
                    p.reroute_count += 1
                    self.reconsidered.add(p.operation_id)
                    current = next((e for e in evals if e.route.nodes == old.nodes), best)
                    self.policy._record(
                        ctx, p, "capacity", None, evals, current, best, True,
                        f"No route fitted at t={p.ready:g} ({blocking}); at the earliest feasible time t={t:g} "
                        f"the lowest-cost feasible route is {best.route.short} instead of {old.short}.",
                        None, old)
            else:
                demands = [d.shifted(t - p.start) for d in p.demands]
                if not self.ledger.fits(demands, include_tentative=False):
                    continue
                p.start, p.demands = t, demands
                p.reservations = self.ledger.add_tentative(demands)
            self.ledger.commit(p.reservations)
            sched = self._finalize(p, ctx.index)
            sched.deferred = t > p.ready + EPS
            sched.defer_duration = t - p.ready
            sched.defer_retries = retries
            sched.defer_reason = blocking
            op = self.dag.operations.get(p.operation_id)
            if op is not None and sched.deferred:
                op.status = OperationStatus.DEFERRED
            self.deferrals.append(DeferralRecord(p.operation_id, p.label, ctx.index, p.ready, t, retries, blocking,
                                                 p.route.short if p.route else None))
            LOG.info(f"Deferred operation {p.operation_id} scheduled at t={t:g} (waited {t - p.ready:g}, "
                     f"{retries} retries)" + (f" on route {p.route.short}" if p.route else ""))
            return
        raise SchedulingError(
            f"operation {p.operation_id} ({p.label}) can never be placed: {blocking}. The demand exceeds the "
            f"capacity of every allowed route even when all other reservations have finished.")

    def _finalize(self, p: Proposal, window: int) -> ScheduledOperation:
        sched = ScheduledOperation(
            operation_id=p.operation_id, label=p.label, gate_type=p.gate_type, kind=p.kind,
            logical_qubits=p.logical_qubits,
            physical_qubits=tuple(self.mapping.physical_of(q).id for q in p.logical_qubits),
            qpus=p.qpus, window=window, sequence=next(self._seq), ready_time=p.ready, start=p.start, end=p.end,
            route=p.route, initial_route=p.initial_route,
            timing=p.timing.to_dict() if p.timing else {}, reservations=list(p.reservations),
            reroute_count=p.reroute_count)
        op = self.dag.operations.get(p.operation_id)
        if op is not None:
            sched.parameters, sched.clbits = op.parameters, op.clbits
            sched.condition_id, sched.condition_text = op.condition_id, op.condition_text
            sched.condition_clbits = op.condition_clbits
            for c in op.clbits:
                self._clbit_source[c] = (p.qpus[0], p.end)
            op.status = OperationStatus.SCHEDULED
        self.scheduled[p.operation_id] = sched
        self._end[p.operation_id] = p.end
        for q in p.logical_qubits:
            self._qubit_free[q] = max(self._qubit_free.get(q, 0.0), p.end)
        return sched

    # ========================================================= repartitioning
    def _maybe_repartition(self, ctx: WindowContext, later_layers: list[list[int]], summary: WindowSummary) -> int:
        assert self.repartitioner is not None
        region = self.repartitioner.observe(ctx.events)
        if not region or not later_layers:
            return 0
        remaining = [oid for layer in later_layers for oid in layer]
        ev = self.repartitioner.propose(ctx.index, region, self.mapping, self.dag.operations, remaining,
                                        self.ledger, summary.start, summary.end)
        if ev is None:
            return 0
        for c in ev.selected:
            move_id, change = self._schedule_move(ctx, c)
            ev.move_operation_ids.append(move_id)
            ev.mapping_changes.append(change)
        self.repartition_events.append(ev)
        LOG.info(f"Repartition check after window {ctx.index} (region {region}): {ev.reason}")
        return len(ev.selected)

    def _schedule_move(self, ctx: WindowContext, c: MoveCandidate) -> tuple[int, dict]:
        q, src, tgt = c.logical_qubit, c.source_qpu, c.target_qpu
        free = self.mapping.available_qubits(tgt)
        slot = min(free, key=lambda s: (self._slot_free.get(s, 0.0), s.index))
        ready = max(self.release_time, self._qubit_free.get(q, 0.0), self._slot_free.get(slot, 0.0))
        move_id = next(self._move_ids)
        route = self.route_gen.shortest(src, tgt)
        p = Proposal(move_id, f"MOVE(q{q}: QPU{src}->QPU{tgt})", "move", ExecutionKind.MOVE, (q,), (src, tgt),
                     ready, ready, 0.0, initial_route=route)
        ctx.set_route(p, route, start=ready)
        ctx.proposals[move_id] = p
        if self.ledger.fits(p.demands, include_tentative=False):
            self.ledger.commit(p.reservations)
            self._finalize(p, ctx.index)
        else:
            blocking = self._blocking(p)
            ctx.withdraw(p)
            self._schedule_deferred(ctx, p, blocking)
        old_slot = self.mapping.physical_of(q)
        sched = self.scheduled[move_id]
        change = self.mapping.move(q, tgt, time=sched.end, operation_id=move_id, target=slot,
                                   reason=f"selective repartitioning (net gain {c.gain:.2f})")
        sched.physical_qubits = (old_slot.id, slot.id)
        self._slot_free[old_slot] = sched.end
        self._qubit_free[q] = sched.end
        LOG.info(f"Moved q{q} {old_slot.id} -> {slot.id} via {sched.route.short} "
                 f"during [{sched.start:g}, {sched.end:g})")
        return move_id, change.to_dict()

    # ================================================================ finish
    def _finish(self) -> PlanningOutcome:
        plan = ExecutionPlan(self.policy.name, dict(self.scheduled), list(self.mapping.changes),
                             self.initial_mapping.to_dict(), self.mapping.to_dict())
        problems = plan.validate(self.dag) + self.ledger.audit()
        if problems:
            raise ValidationError("execution plan failed validation:\n  " + "\n  ".join(problems[:20]))
        # time-based deferred-queue length: max number of operations simultaneously waiting
        marks = sorted([(d.ready, 1) for d in self.deferrals if d.defer_duration > EPS]
                       + [(d.start, -1) for d in self.deferrals if d.defer_duration > EPS],
                       key=lambda x: (x[0], x[1]))
        cur = peak = 0
        for _, delta in marks:
            cur += delta
            peak = max(peak, cur)
        return PlanningOutcome(plan, self.ledger, self.events, self.decisions, self.deferrals,
                               self.repartition_events, self.windows, self.mapping, self.reconsidered, peak,
                               self.detector.seconds, self.route_gen.cache_stats())


def initial_routes(dag: OperationDAG, mapping: QubitMapping, route_gen: RouteGenerator) -> dict[int, Route]:
    """Initial (candidate) route of every remote operation under ``mapping`` - used by ``routing_only`` mode."""
    out = {}
    for op in dag:
        if op.requires_interaction:
            a, b = (mapping.qpu_of(q) for q in op.logical_qubits)
            if a != b:
                out[op.operation_id] = route_gen.shortest(a, b)
    return out

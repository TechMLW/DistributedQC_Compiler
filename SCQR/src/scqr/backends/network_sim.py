"""Backend-independent replay of an SCQR execution plan on a discrete-event network simulator.

SCQR makes every routing / scheduling decision; the simulator only *executes*
the finished :class:`~scqr.scheduling.plan.ExecutionPlan`. A simulator is
plugged in through :class:`SimulationKernel` (timers, single-hop classical and
quantum transmission, and a handful of quantum-state primitives). The replay
logic below is shared by every kernel, so all backends execute the same
protocol.

Protocol executed for a remote operation over route ``n0 -> ... -> nk`` with
``p`` EPR pairs (mirrors :mod:`scqr.resources.demand`):

1. *Entanglement generation* - for every hop and pair the upstream QPU waits
   ``epr_generation``, creates a Werner pair of the link's source fidelity and
   sends one half through the hop's quantum channel (delay = link latency); the
   channel applies the link's depolarizing ``error_rate`` on arrival.
2. *Entanglement swapping* - an intermediate QPU performs a Bell measurement
   ``entanglement_swap`` after both of its halves are present and sends the
   two outcome bits hop-by-hop to the destination over classical channels; the
   destination applies the accumulated Pauli correction ``X^(sum m2) Z^(sum m1)``.
3. *Teleportation protocol* - local steps are timers, the two classical
   messages travel hop-by-hop along the route (real channel delays).

Modelling boundaries (documented, configurable where possible):

* Data qubits are not simulated here - quantum correctness of the computation
  is validated with Qiskit (:mod:`scqr.validation`). This backend simulates the
  entanglement resources (real density-matrix states), timing, classical
  communication and memory occupancy.
* The start of the teleportation protocol is triggered when the end-to-end
  pair is established (control-plane "ready" knowledge is not delayed).
* Optional memory decoherence: each EPR half depolarizes with probability
  ``1 - exp(-t_wait / memory_coherence_time)``.

An operation starts at ``max(planned start, completion of its dependencies)``,
so the simulator replays the plan's resource arbitration while measuring the
actual protocol timing.
"""

from __future__ import annotations

import math
import time as _time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable

from scqr.circuit.dag import OperationDAG
from scqr.config import NetworkSimulationConfig, TimingConfig
from scqr.hardware.topology import NetworkTopology
from scqr.logging_utils import get_logger
from scqr.routing.routes import Route
from scqr.scheduling.plan import ExecutionKind, ExecutionPlan, ScheduledOperation

LOG = get_logger("backends.network_sim")
REL_TOLERANCE = 1e-6  # relative timing tolerance (float accumulation)


class SimulationKernel(ABC):
    """Minimal interface a discrete-event quantum-network simulator must provide (times in ns)."""

    name = "abstract"
    #: clock quantum in time units (ns); each scheduled delay may be rounded by up to half of it
    time_resolution: float = 0.0

    @abstractmethod
    def setup(self, topology: NetworkTopology, seed: int, formalism: str) -> None:
        """Create nodes and per-link (both directions) quantum and classical channels."""

    @abstractmethod
    def now(self) -> float: ...

    @abstractmethod
    def call_after(self, delay: float, fn: Callable[..., None], *args: Any) -> None: ...

    @abstractmethod
    def send_classical(self, src: int, dst: int, payload: Any, on_receive: Callable[[Any], None]) -> None:
        """Transmit ``payload`` over the classical channel of the link ``src -> dst`` (neighbours)."""

    @abstractmethod
    def send_qubit(self, src: int, dst: int, qubit: Any, on_receive: Callable[[Any], None]) -> None:
        """Transmit a qubit over the quantum channel of the link ``src -> dst`` (neighbours)."""

    @abstractmethod
    def set_link_latency(self, a: int, b: int, latency: float) -> None:
        """Change the propagation delay of both directions of a link (network dynamics)."""

    # quantum-state primitives -------------------------------------------------
    @abstractmethod
    def new_werner_pair(self, fidelity: float) -> tuple[Any, Any]: ...

    @abstractmethod
    def depolarize(self, qubit: Any, probability: float) -> None: ...

    @abstractmethod
    def bell_measure(self, q1: Any, q2: Any) -> tuple[int, int]:
        """CX(q1,q2); H(q1); measure both -> (m1, m2)."""

    @abstractmethod
    def apply_pauli(self, qubit: Any, x: bool, z: bool) -> None: ...

    @abstractmethod
    def fidelity_phi_plus(self, q1: Any, q2: Any) -> float: ...

    @abstractmethod
    def discard(self, *qubits: Any) -> None: ...

    @abstractmethod
    def run(self) -> None: ...

    @abstractmethod
    def events_processed(self) -> int: ...

    def teardown(self) -> None:
        """Release global simulator state (if any)."""


@dataclass
class _PairState:
    hops_delivered: int = 0
    delivered_hops: set[int] = field(default_factory=set)
    swaps_received: int = 0
    x: bool = False
    z: bool = False
    ready: bool = False
    src_half: Any = None
    dst_half: Any = None
    halves_at: dict[int, list] = field(default_factory=dict)   # intermediate -> [left half, right half]
    created_at: dict[int, float] = field(default_factory=dict)  # id(half) -> creation time


@dataclass
class _OpState:
    sched: ScheduledOperation
    pending_deps: int
    dependents: list[int] = field(default_factory=list)
    route: Route | None = None       # route being executed (runtime rerouting may change it)
    epoch: int = 0                   # incremented on abort; callbacks of older epochs are ignored
    holds: dict[str, int] = field(default_factory=dict)   # resources currently held by this operation
    ready_at: float | None = None    # when all dependencies had completed
    started: bool = False
    start: float | None = None
    end: float | None = None
    pairs: list[_PairState] = field(default_factory=list)
    pairs_ready: int = 0
    branches_left: int = 0
    fidelities: list[float] = field(default_factory=list)


class PlanReplayer:
    """Executes an execution plan on a :class:`SimulationKernel` and collects statistics."""

    def __init__(self, kernel: SimulationKernel, topology: NetworkTopology, timing: TimingConfig,
                 cfg: NetworkSimulationConfig, dynamics=None) -> None:
        self.k = kernel
        self.topology = topology
        self.timing = timing
        self.cfg = cfg
        self.dynamics = dynamics

    # ------------------------------------------------------------------ run
    def run(self, plan: ExecutionPlan, dag: OperationDAG, seed: int) -> dict[str, Any]:
        wall = _time.perf_counter()
        self.k.setup(self.topology, seed, self.cfg.formalism)
        try:
            self._prepare(plan, dag)
            self._schedule_dynamics()
            for oid, st in sorted(self.ops.items()):
                if st.pending_deps == 0:
                    self._schedule_start(oid)
            self.k.run()
            stats = self._statistics(plan, _time.perf_counter() - wall)
        finally:
            self.k.teardown()
        return stats

    def _prepare(self, plan: ExecutionPlan, dag: OperationDAG) -> None:
        ordered = plan.ordered()
        deps: dict[int, set[int]] = {s.operation_id: set() for s in ordered}
        last_on_qubit: dict[int, int] = {}
        for s in ordered:
            op = dag.operations.get(s.operation_id)
            if op is not None:
                deps[s.operation_id].update(p for p in op.predecessors if p in deps)
            for q in s.logical_qubits:
                if q in last_on_qubit:
                    deps[s.operation_id].add(last_on_qubit[q])
                last_on_qubit[q] = s.operation_id
        self.ops = {s.operation_id: _OpState(s, len(deps[s.operation_id]), route=s.route) for s in ordered}
        for oid, ds in deps.items():
            for d in ds:
                self.ops[d].dependents.append(oid)
        # occupancy change log per resource: (time, delta); evaluated with half-open interval semantics
        self.occupancy_log: dict[str, list[tuple[float, int]]] = {}
        self.live: dict[str, int] = {}   # current occupancy per resource
        self.counters = {"classical_messages": 0, "qubit_transmissions": 0, "epr_pairs_generated": 0,
                         "entanglement_swaps": 0}
        self.trace: list[dict[str, Any]] = []
        self.fidelity_pairs: list[tuple[float, float]] = []  # (measured, analytic)

    def _schedule_dynamics(self) -> None:
        """Replay: latency changes take effect in the simulated channels (outages are already avoided
        by the plan, which saw them as zero capacity)."""
        if self.dynamics is not None:
            for e in self.dynamics.events:
                if e.type == "latency":
                    self.k.call_after(e.time, self.k.set_link_latency, e.link[0], e.link[1], e.value)

    # --------------------------------------------------------- bookkeeping
    def _event(self, oid: int, what: str, **data: Any) -> None:
        self.trace.append({"time": self.k.now(), "operation_id": oid, "event": what, **data})

    def _hold(self, oid: int, resource: str, delta: int) -> None:
        """Acquire (+) or release (-) ``delta`` units of ``resource`` on behalf of operation ``oid``."""
        if delta == 0:
            return
        self.occupancy_log.setdefault(resource, []).append((self.k.now(), delta))
        self.live[resource] = self.live.get(resource, 0) + delta
        holds = self.ops[oid].holds
        holds[resource] = holds.get(resource, 0) + delta
        if holds[resource] == 0:
            del holds[resource]
        if delta < 0:
            self._released(resource)

    def _released(self, resource: str) -> None:
        """Hook: capacity became available (runtime admission control retries waiting operations)."""

    def _comm(self, oid: int, qpu: int, delta: int) -> None:
        self._hold(oid, f"comm:{qpu}", delta)

    def _link(self, oid: int, a: int, b: int, delta: int) -> None:
        self._hold(oid, f"link:{min(a, b)}-{max(a, b)}", delta)

    def _capacity(self, resource: str, t: float = 0.0) -> int:
        kind, ident = resource.split(":")
        if kind == "comm":
            return self.topology.qpus[int(ident)].communication_qubits
        if kind == "gate":
            return self.topology.qpus[int(ident)].local_gate_resources
        a, b = (int(x) for x in ident.split("-"))
        if self.dynamics is not None:
            return self.dynamics.capacity_at(a, b, t)
        return self.topology.links[(a, b)].effective_capacity

    def _after(self, oid: int, delay: float, fn: Callable[..., None], *args: Any) -> None:
        """``call_after`` guarded by the operation's epoch (aborted work is silently dropped)."""
        epoch = self.ops[oid].epoch
        self.k.call_after(delay, self._guarded, oid, epoch, fn, args)

    def _guarded(self, oid: int, epoch: int, fn: Callable[..., None], args: tuple) -> None:
        if self.ops[oid].epoch == epoch:
            fn(*args)

    def _guard(self, oid: int, fn: Callable[..., None]) -> Callable[..., None]:
        epoch = self.ops[oid].epoch
        return lambda *a: self._guarded(oid, epoch, fn, a)

    def _occupancy(self) -> tuple[dict[str, int], list[str]]:
        """Peak occupancy per resource and capacity violations.

        Same semantics as the reservation ledger: occupancy intervals are half-open,
        so at equal timestamps releases are applied before acquisitions.
        """
        peaks: dict[str, int] = {}
        violations: list[str] = []
        for res, log in sorted(self.occupancy_log.items()):
            cur = peak = 0
            for t, delta in sorted(log, key=lambda x: (round(x[0], 6), x[1])):
                cur += delta
                if cur > peak:
                    peak = cur
                cap = self._capacity(res, t)
                if cur > cap and delta > 0:
                    violations.append(f"{res} occupancy {cur} > capacity {cap} at t={t:g}")
            peaks[res] = peak
        return peaks, violations

    # ------------------------------------------------------------ lifecycle
    def _schedule_start(self, oid: int) -> None:
        st = self.ops[oid]
        delay = max(0.0, st.sched.start - self.k.now())
        self.k.call_after(delay, self._start, oid)

    def _start(self, oid: int) -> None:
        st = self.ops[oid]
        st.started, st.start = True, self.k.now()
        self._event(oid, "start", kind=st.sched.kind.value)
        s = st.sched
        if s.kind in (ExecutionKind.REMOTE, ExecutionKind.MOVE):
            self._start_remote(oid)
        else:
            self._after(oid, s.duration, self._finish, oid)

    def _finish(self, oid: int) -> None:
        st = self.ops[oid]
        st.end = self.k.now()
        self._event(oid, "complete")
        for d in st.dependents:
            dst = self.ops[d]
            dst.pending_deps -= 1
            if dst.pending_deps == 0:
                self._schedule_start(d)

    # ------------------------------------------------------- classical paths
    def _send_path(self, path: list[int], payload: Any, on_arrive: Callable[[Any], None]) -> None:
        """Forward a classical message hop-by-hop along ``path``; add processing time at the end."""
        if len(path) < 2:
            self.k.call_after(self.timing.classical_processing, on_arrive, payload)
            return

        def hop(i: int, msg: Any) -> None:
            if i == len(path) - 1:
                self.k.call_after(self.timing.classical_processing, on_arrive, msg)
                return
            self.counters["classical_messages"] += 1
            self.k.send_classical(path[i], path[i + 1], msg, lambda m: hop(i + 1, m))
        # (``on_arrive`` callers pass epoch-guarded callbacks)

        hop(0, payload)

    # ---------------------------------------------------- entanglement setup
    def _start_remote(self, oid: int, acquire: bool = True) -> None:
        st = self.ops[oid]
        nodes = list(st.route.nodes)
        p = int(self.timing.epr_pairs.get(st.sched.gate_type, 1))
        st.pairs = [_PairState() for _ in range(p)]
        st.pairs_ready = 0
        for j in range(p):
            for i, (a, b) in enumerate(zip(nodes, nodes[1:])):
                if acquire:
                    self._comm(oid, a, 1)
                    self._comm(oid, b, 1)
                    self._link(oid, a, b, 1)
                self._generate(oid, j, i, a, b)

    def _generate(self, oid: int, j: int, i: int, a: int, b: int) -> None:
        """Entanglement generation on hop ``i`` (deterministic: one attempt of ``epr_generation``)."""
        self._after(oid, self.timing.epr_generation, self._emit, oid, j, i, a, b)

    def _emit(self, oid: int, j: int, i: int, a: int, b: int) -> None:
        link = self.topology.link(a, b)
        qa, qb = self.k.new_werner_pair(link.fidelity)
        self.counters["epr_pairs_generated"] += 1
        pair = self.ops[oid].pairs[j]
        pair.created_at[id(qa)] = pair.created_at[id(qb)] = self.k.now()
        self._register_half(oid, j, i, "left", qa)
        self.counters["qubit_transmissions"] += 1
        self.k.send_qubit(a, b, qb, self._guard(oid, lambda q: self._arrive(oid, j, i, a, b, q)))

    def _arrive(self, oid: int, j: int, i: int, a: int, b: int, q: Any) -> None:
        link = self.topology.link(a, b)
        if link.error_rate > 0:
            self.k.depolarize(q, link.error_rate)
        self._link(oid, a, b, -1)
        self._register_half(oid, j, i, "right", q)
        pair = self.ops[oid].pairs[j]
        pair.hops_delivered += 1
        pair.delivered_hops.add(i)
        self._event(oid, "hop_delivered", pair=j, hop=f"{a}-{b}")
        self._check_pair(oid, j)

    def _register_half(self, oid: int, j: int, hop: int, side: str, q: Any) -> None:
        """Record where a half lives: left half of hop i sits on node i, right half on node i+1."""
        st = self.ops[oid]
        nodes = st.route.nodes
        pair = st.pairs[j]
        node = nodes[hop] if side == "left" else nodes[hop + 1]
        if node == nodes[0]:
            pair.src_half = q
        elif node == nodes[-1]:
            pair.dst_half = q
        else:
            slot = pair.halves_at.setdefault(node, [None, None])
            slot[0 if side == "right" else 1] = q   # [half from upstream hop, half of downstream hop]
            if slot[0] is not None and slot[1] is not None:
                self._after(oid, self.timing.entanglement_swap, self._swap, oid, j, node)

    def _swap(self, oid: int, j: int, node: int) -> None:
        st = self.ops[oid]
        pair = st.pairs[j]
        left, right = pair.halves_at[node]
        m1, m2 = self.k.bell_measure(left, right)
        self.k.discard(left, right)
        self._comm(oid, node, -2)
        self.counters["entanglement_swaps"] += 1
        self._event(oid, "swap", pair=j, node=node, m1=m1, m2=m2)
        nodes = list(st.route.nodes)
        path = nodes[nodes.index(node):]
        self._send_path(path, (m1, m2), self._guard(oid, lambda msg: self._swap_result(oid, j, msg)))

    def _swap_result(self, oid: int, j: int, msg: tuple[int, int]) -> None:
        pair = self.ops[oid].pairs[j]
        m1, m2 = msg
        pair.z ^= bool(m1)
        pair.x ^= bool(m2)
        pair.swaps_received += 1
        self._check_pair(oid, j)

    def _check_pair(self, oid: int, j: int) -> None:
        st = self.ops[oid]
        pair = st.pairs[j]
        hops = st.route.hops
        if pair.ready or pair.hops_delivered < hops or pair.swaps_received < hops - 1:
            return
        pair.ready = True
        self.k.apply_pauli(pair.dst_half, pair.x, pair.z)
        t_coh = self.cfg.memory_coherence_time
        if t_coh:
            for h in (pair.src_half, pair.dst_half):
                wait = self.k.now() - pair.created_at.get(id(h), self.k.now())
                self.k.depolarize(h, 1.0 - math.exp(-wait / t_coh))
        f = self.k.fidelity_phi_plus(pair.src_half, pair.dst_half)
        st.fidelities.append(f)
        self.fidelity_pairs.append((f, st.route.fidelity))
        self._event(oid, "pair_ready", pair=j, fidelity=f)
        st.pairs_ready += 1
        if st.pairs_ready == len(st.pairs):
            self._teleport_protocol(oid)

    # ------------------------------------------------------ gate teleportation
    def _teleport_protocol(self, oid: int) -> None:
        st = self.ops[oid]
        s = st.sched
        t = self.timing
        nodes = list(st.route.nodes)
        src, dst = nodes[0], nodes[-1]
        fwd, back = nodes, list(reversed(nodes))
        p = len(st.pairs)

        def release(qpu: int, j: int) -> None:
            pair = st.pairs[j]
            half = pair.src_half if qpu == src else pair.dst_half
            self.k.discard(half)
            self._comm(oid, qpu, -1)

        if s.gate_type in ("move", "swap"):
            # teleportation(s): Bell measurement at the sender, message, Pauli corrections + local swap
            directions = [(src, dst, fwd, 0)] if s.gate_type == "move" else [(src, dst, fwd, 0), (dst, src, back, 1)]
            st.branches_left = len(directions)
            for sender, receiver, path, j in directions:
                def measured(sender=sender, receiver=receiver, path=path, j=j):
                    release(sender, j)
                    self._send_path(path, ("corrections", j), self._guard(oid, lambda _m, receiver=receiver, j=j:
                                    self._after(oid, 2 * t.single_qubit_gate + 3 * t.two_qubit_gate, done_branch,
                                                receiver, j)))
                self._after(oid, t.two_qubit_gate + t.single_qubit_gate + t.measurement, measured)

            def done_branch(receiver: int, j: int) -> None:
                release(receiver, j)
                st.branches_left -= 1
                if st.branches_left == 0:
                    self._finish(oid)
            if p != len(directions):  # pragma: no cover - guarded by epr_pairs validation
                raise RuntimeError(f"{s.gate_type} expects {len(directions)} EPR pairs, got {p}")
            return

        # CX / CZ / ECR: cat-entangler at the source, cat-disentangler at the destination
        def source_measured() -> None:
            release(src, 0)
            self._send_path(fwd, ("cat", 0), self._guard(oid, lambda _m: self._after(
                oid, t.single_qubit_gate + t.two_qubit_gate + t.single_qubit_gate + t.measurement, dest_measured)))

        def dest_measured() -> None:
            release(dst, 0)
            self._send_path(back, ("disentangle", 0), self._guard(oid, lambda _m: self._after(
                oid, t.single_qubit_gate, self._finish, oid)))

        self._after(oid, t.two_qubit_gate + t.measurement, source_measured)

    # -------------------------------------------------------------- statistics
    def _statistics(self, plan: ExecutionPlan, wall: float) -> dict[str, Any]:
        unfinished = [oid for oid, st in self.ops.items() if st.end is None]
        # clock quantisation accumulates along dependency chains (one rounding per scheduled delay)
        events_bound = max(16, len(self.trace))
        tol = lambda t: max(self.k.time_resolution * events_bound, REL_TOLERANCE * abs(t), 1e-9)
        dev_end, dev_start, rows = [], [], []
        for oid, st in sorted(self.ops.items()):
            s = st.sched
            if st.end is None:
                continue
            dev_start.append((st.start - s.start, tol(s.start)))
            dev_end.append((st.end - s.end, tol(s.end)))
            rows.append({"operation_id": oid, "label": s.label, "kind": s.kind.value,
                         "planned_start": s.start, "planned_end": s.end, "simulated_start": st.start,
                         "simulated_end": st.end, "epr_fidelities": st.fidelities})
        measured = [m for m, _ in self.fidelity_pairs]
        peaks, violations = self._occupancy()
        analytic_err = [abs(m - a) for m, a in self.fidelity_pairs]
        return {
            "backend": self.k.name,
            "runtime_seconds": wall,
            "events_processed": self.k.events_processed(),
            "operations_completed": len(rows),
            "operations_unfinished": unfinished,
            "simulated_makespan": max((st.end for st in self.ops.values() if st.end is not None), default=0.0),
            "planned_makespan": plan.makespan,
            "max_timing_deviation": max((abs(d) for d, _ in dev_end + dev_start), default=0.0),
            "mean_end_deviation": (sum(d for d, _ in dev_end) / len(dev_end)) if dev_end else 0.0,
            "timing_mismatches": sum(abs(d) > t for d, t in dev_end + dev_start),
            # the planner's timing model is an upper bound (e.g. repeaters may swap before the slowest hop
            # completes), so operations may finish early; finishing late would indicate a model error
            "early_operations": sum(d < -t for d, t in dev_end),
            "late_operations": sum(d > t for d, t in dev_end),
            "mean_epr_fidelity": (sum(measured) / len(measured)) if measured else None,
            "min_epr_fidelity": min(measured) if measured else None,
            "max_analytic_fidelity_error": max(analytic_err) if analytic_err else None,
            "comm_peak_occupancy": {r: v for r, v in peaks.items() if r.startswith("comm:")},
            "link_peak_generation": {r: v for r, v in peaks.items() if r.startswith("link:")},
            "occupancy_violations": violations,
            **self.counters,
            "operations": rows,
            "events": self.trace,
        }

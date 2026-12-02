"""Runtime execution with online SCQR (mode ``runtime_simulation``).

The planner's execution plan assumes deterministic entanglement generation and
known network conditions. At run time neither holds. :class:`RuntimeExecutor`
*executes* the program inside the discrete-event simulator instead of replaying
the plan:

* operations start as soon as their dependencies have completed (ASAP);
* **online admission control** - before a remote operation starts it must
  acquire every resource of its route *now* (link generation slots,
  communication qubits); capacity is never exceeded;
* **stochastic entanglement** - each hop runs generation attempts of duration
  ``epr_generation * p`` that succeed with probability
  ``p = runtime.epr_success_probability`` (same mean as the planner assumes);
* **network dynamics** - link ``down``/``up``/``capacity``/``latency`` events
  (explicit and random failures) happen during the simulation; generation on a
  link fails while it is down;
* **runtime policy** - when an operation is admitted, its route is checked
  against the *live* state and announced maintenance (explicit ``down`` events
  within the operation's expected duration; random failures are not known in
  advance):

  - ``static``: use the planned route; wait while it is unavailable;
  - ``scqr``: only if the planned route is blocked (or, with
    ``runtime.reroute_trigger: congestion``, its live utilization would reach the
    congestion trigger), evaluate alternatives (live objective)
    and switch to the best feasible one if it improves the objective by at least
    ``scqr.min_improvement``; otherwise keep the route (or wait). When a link
    fails, only the in-flight operations whose undelivered hops use it are
    aborted and rerouted (``runtime.reroute_in_flight``);
  - ``global``: whenever any admission triggers, every waiting remote
    operation's route is re-evaluated.

Every runtime rerouting decision is recorded with an explanation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from scqr.backends.network_sim import PlanReplayer, SimulationKernel
from scqr.circuit.dag import OperationDAG
from scqr.config import SCQRConfig
from scqr.hardware.dynamics import LinkEvent, NetworkDynamics
from scqr.hardware.topology import NetworkTopology
from scqr.logging_utils import get_logger
from scqr.resources.demand import DemandModel
from scqr.routing.routes import Route, RouteGenerator, route_extra_hops
from scqr.scheduling.plan import ExecutionKind, ExecutionPlan

LOG = get_logger("backends.runtime")


@dataclass
class RuntimeDecision:
    time: float
    operation_id: int
    label: str
    trigger: str              # congestion | blocked | link_failure | global
    old_route: str
    new_route: str
    old_cost: float
    new_cost: float
    old_max_utilization: float
    new_max_utilization: float
    candidates: list[dict[str, Any]]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return dict(vars(self))


class RuntimeExecutor(PlanReplayer):
    def __init__(self, kernel: SimulationKernel, topology: NetworkTopology, cfg: SCQRConfig,
                 route_gen: RouteGenerator, dynamics: NetworkDynamics | None, policy: str) -> None:
        super().__init__(kernel, topology, cfg.timing, cfg.network_simulation, dynamics)
        self.scfg = cfg
        self.demand_model = DemandModel(topology, cfg.timing)
        self.route_gen = route_gen
        self.policy = policy
        self.p_success = cfg.runtime.epr_success_probability
        self.trigger = cfg.congestion.trigger_level

    # ------------------------------------------------------------------- run
    def run(self, plan: ExecutionPlan, dag: OperationDAG, seed: int) -> dict[str, Any]:
        self.rng = np.random.default_rng(seed)
        self.link_up = {k: l.effective_capacity > 0 for k, l in self.topology.links.items()}
        self.link_cap = {k: l.effective_capacity for k, l in self.topology.links.items()}
        self.queue: list[int] = []
        self.admit_pending = False
        self.decisions: list[RuntimeDecision] = []
        self.rt = {"attempts": 0, "failed_attempts": 0, "aborted_operations": 0, "link_failures": 0,
                   "reconsidered_operations": 0, "admission_waits": 0, "total_admission_wait": 0.0}
        self._reconsidered: set[int] = set()
        # capacity changes as the simulator applied them (simulated clock), used by the occupancy audit
        self.cap_log: dict[str, list[tuple[float, int]]] = {
            f"link:{a}-{b}": [(0.0, self.link_cap[(a, b)] if self.link_up[(a, b)] else 0)]
            for (a, b) in self.topology.links}
        return super().run(plan, dag, seed)

    def _capacity(self, resource: str, t: float = 0.0) -> int:
        log = getattr(self, "cap_log", {}).get(resource)
        if log is None:
            return super()._capacity(resource, t)
        cap = log[0][1]
        for when, c in log:   # last change at or before t (changes at t are already in force)
            if when <= t + 1e-12:
                cap = c
            else:
                break
        return cap

    def _log_capacity(self, key: tuple[int, int]) -> None:
        self.cap_log[f"link:{key[0]}-{key[1]}"].append(
            (self.k.now(), self.link_cap[key] if self.link_up[key] else 0))

    def _schedule_dynamics(self) -> None:
        if self.dynamics is not None:  # every link event happens inside the simulation
            for e in self.dynamics.events:
                self.k.call_after(e.time, self._network_event, e)

    def _live_capacity(self, resource: str) -> int:
        kind, ident = resource.split(":")
        if kind == "link":
            a, b = (int(x) for x in ident.split("-"))
            return self.link_cap[(a, b)] if self.link_up[(a, b)] else 0
        return super()._capacity(resource)

    # ------------------------------------------------------------ admission
    def _schedule_start(self, oid: int) -> None:
        st = self.ops[oid]
        st.ready_at = self.k.now()
        self.queue.append(oid)
        self._request_admission()

    def _released(self, resource: str) -> None:
        if self.queue:
            self._request_admission()

    def _request_admission(self) -> None:
        if not self.admit_pending:
            self.admit_pending = True
            self.k.call_after(0.0, self._admit)

    def _admit(self) -> None:
        self.admit_pending = False
        # FIFO by readiness, ties broken by the planned order (the plan's resource arbitration)
        order = sorted(self.queue, key=lambda o: (self.ops[o].ready_at, self.ops[o].sched.start, o))
        for oid in order:
            st = self.ops[oid]
            s = st.sched
            if s.kind is ExecutionKind.SYNC:
                self._launch(oid)
                continue
            if s.kind is ExecutionKind.LOCAL:
                res = f"gate:{s.qpus[0]}"
                if s.duration <= 0 or self.live.get(res, 0) + 1 <= self._live_capacity(res):
                    if s.duration > 0:
                        self._hold(oid, res, 1)
                    self._launch(oid)
                continue
            route = self._choose_route(oid)
            if route is None:
                continue
            st.route = route
            self._acquire_route(oid, route)
            self._launch(oid)

    def _launch(self, oid: int) -> None:
        st = self.ops[oid]
        self.queue.remove(oid)
        wait = self.k.now() - (st.ready_at or self.k.now())
        if wait > 1e-9:
            self.rt["admission_waits"] += 1
            self.rt["total_admission_wait"] += wait
        self._start(oid)

    def _finish(self, oid: int) -> None:
        st = self.ops[oid]
        res = f"gate:{st.sched.qpus[0]}"
        if st.sched.kind is ExecutionKind.LOCAL and st.holds.get(res):
            self._hold(oid, res, -1)
        super()._finish(oid)

    # ---------------------------------------------------------- route choice
    def _demands(self, oid: int, route: Route) -> dict[str, int]:
        p = int(self.timing.epr_pairs.get(self.ops[oid].sched.gate_type, 1))
        out: dict[str, int] = {}
        for a, b in route.links:
            key = f"link:{min(a, b)}-{max(a, b)}"
            out[key] = out.get(key, 0) + p
        for n in (route.source, route.destination):
            out[f"comm:{n}"] = out.get(f"comm:{n}", 0) + p
        for n in route.intermediates:
            out[f"comm:{n}"] = out.get(f"comm:{n}", 0) + 2 * p
        return out

    def _evaluate(self, oid: int, route: Route, ref_latency: float, ref_fidelity: float) -> dict[str, Any]:
        util = {}
        feasible = True
        outage = None
        if self.dynamics is not None:  # announced maintenance windows are known in advance
            horizon = self.k.now() + self.demand_model.remote_timing(route, self.ops[oid].sched.gate_type).total
            outage = next((f"link:{a}-{b}" for a, b in route.links
                           if self.dynamics.scheduled_outage(a, b, self.k.now(), horizon)), None)
            if outage:
                feasible = False
        for res, d in self._demands(oid, route).items():
            cap = self._live_capacity(res)
            u = math.inf if cap <= 0 else (self.live.get(res, 0) + d) / cap
            util[res] = u
            if u > 1.0 + 1e-9:
                feasible = False
        u_max = max(util.values())
        w = self.scfg.scqr.objective
        lat = (route.latency - ref_latency) / max(ref_latency, 1.0)
        err = (ref_fidelity - route.fidelity) / ref_fidelity if ref_fidelity > 0 else 0.0
        cost = (w.congestion * min(u_max, 10.0) + w.latency * lat + w.hops * route_extra_hops(route, self.topology)
                + w.error * err)
        bottleneck = outage or max(util, key=lambda r: (util[r], r))
        return {"route": route.short, "feasible": feasible, "max_utilization": u_max, "cost": cost,
                "bottleneck": bottleneck, "scheduled_outage": outage}

    def _choose_route(self, oid: int) -> Route | None:
        st = self.ops[oid]
        current = st.route
        if self.policy == "static":
            cur = self._evaluate(oid, current, current.latency, current.fidelity)
            ok = cur["feasible"] or (cur["scheduled_outage"] and cur["max_utilization"] <= 1.0 + 1e-9)
            return current if ok else None   # static routing ignores announcements; it only waits for capacity
        src, dst = current.source, current.destination
        cands = {r.nodes: r for r in self.route_gen.candidates(src, dst)}
        cands.setdefault(current.nodes, current)
        down = [k for k, up in self.link_up.items() if not up]
        alt = self.route_gen.avoiding(src, dst, excluded_links=down) if down else None
        if alt is not None:
            cands.setdefault(alt.nodes, alt)
        routes = list(cands.values())
        ref_lat = min(r.latency for r in routes)
        ref_f = max(r.fidelity for r in routes)
        cur = self._evaluate(oid, current, ref_lat, ref_f)
        congested = (not cur["feasible"]) or (self.scfg.runtime.reroute_trigger == "congestion"
                                               and cur["max_utilization"] >= self.trigger - 1e-9)
        if not congested:
            return current
        self._reconsidered.add(oid)
        evals = [(r, self._evaluate(oid, r, ref_lat, ref_f)) for r in routes]
        feasible = [(r, e) for r, e in evals if e["feasible"]]
        if not feasible:
            return None
        best_r, best_e = min(feasible, key=lambda x: (round(x[1]["cost"], 9), x[0].hops, x[0].latency, x[0].nodes))
        if best_r.nodes == current.nodes or (cur["feasible"] and
                                             cur["cost"] - best_e["cost"] < self.scfg.scqr.min_improvement):
            return current if cur["feasible"] else None
        trigger = "blocked" if not cur["feasible"] else "congestion"
        self._record(oid, trigger, current, best_r, cur, best_e, [e for _, e in evals])
        if self.policy == "global":
            self._global_reconsider(exclude=oid)
        return best_r

    def _global_reconsider(self, exclude: int) -> None:
        """Global policy: re-evaluate the route of every waiting remote operation."""
        for oid in list(self.queue):
            st = self.ops[oid]
            if oid == exclude or st.sched.kind not in (ExecutionKind.REMOTE, ExecutionKind.MOVE):
                continue
            self._reconsidered.add(oid)
            src, dst = st.route.source, st.route.destination
            routes = {r.nodes: r for r in self.route_gen.candidates(src, dst)}
            routes.setdefault(st.route.nodes, st.route)
            ref_lat = min(r.latency for r in routes.values())
            ref_f = max(r.fidelity for r in routes.values())
            evals = [(r, self._evaluate(oid, r, ref_lat, ref_f)) for r in routes.values()]
            feasible = [(r, e) for r, e in evals if e["feasible"]] or evals
            best_r, best_e = min(feasible, key=lambda x: (round(x[1]["cost"], 9), x[0].hops, x[0].nodes))
            if best_r.nodes != st.route.nodes:
                cur = next(e for r, e in evals if r.nodes == st.route.nodes)
                self._record(oid, "global", st.route, best_r, cur, best_e, [e for _, e in evals])
                st.route = best_r

    def _record(self, oid, trigger, old: Route, new: Route, cur, best, evals) -> None:
        if trigger == "blocked":
            why = (f"the route {old.short} cannot be admitted now ({cur['bottleneck']} at "
                   f"{cur['max_utilization']:.2f} of live capacity)")
        elif trigger == "congestion":
            why = (f"admitting on {old.short} would bring {cur['bottleneck']} to live utilization "
                   f"{cur['max_utilization']:.2f} >= trigger {self.trigger:.2f}")
        elif trigger == "link_failure":
            why = f"a link of {old.short} failed while the operation was generating entanglement"
        else:
            why = "global runtime rerouting re-evaluated every waiting operation"
        was = "unavailable" if math.isinf(cur["cost"]) else f"{cur['cost']:.3f}"
        d = RuntimeDecision(self.k.now(), oid, self.ops[oid].sched.label, trigger, old.short, new.short,
                            cur["cost"], best["cost"], cur["max_utilization"], best["max_utilization"], evals,
                            f"Rerouted at t={self.k.now():g} because {why}; {new.short} is feasible "
                            f"now with objective {best['cost']:.3f} (old route: {was}).")
        self.decisions.append(d)
        self._event(oid, "runtime_reroute", old=old.short, new=new.short, trigger=trigger)
        LOG.info(d.reason)

    def _acquire_route(self, oid: int, route: Route) -> None:
        for res, d in self._demands(oid, route).items():
            self._hold(oid, res, d)

    def _start_remote(self, oid: int, acquire: bool = True) -> None:
        super()._start_remote(oid, acquire=False)  # resources were acquired at admission

    # ------------------------------------------------- stochastic generation
    def _generate(self, oid: int, j: int, i: int, a: int, b: int, attempt: int = 0) -> None:
        dt = self.timing.epr_generation * self.p_success
        self._after(oid, dt, self._attempt, oid, j, i, a, b, attempt + 1)

    def _attempt(self, oid: int, j: int, i: int, a: int, b: int, attempt: int) -> None:
        self.rt["attempts"] += 1
        key = (min(a, b), max(a, b))
        ok = self.link_up[key] and (self.p_success >= 1.0 or self.rng.random() < self.p_success)
        if ok:
            self._emit(oid, j, i, a, b)
            return
        self.rt["failed_attempts"] += 1
        if attempt >= self.scfg.runtime.max_attempts:
            raise RuntimeError(f"operation {oid}: no entanglement on link {a}-{b} after {attempt} attempts")
        self._generate(oid, j, i, a, b, attempt)

    # ------------------------------------------------------- network events
    def _network_event(self, e: LinkEvent) -> None:
        key = e.link
        if e.type == "down":
            self.link_up[key] = False
            self.rt["link_failures"] += 1
            self._event(-1, "link_down", link=f"{key[0]}-{key[1]}")
            if self.scfg.runtime.reroute_in_flight and self.policy != "static":
                self._abort_affected(key)
        elif e.type == "up":
            self.link_up[key] = True
            self._event(-1, "link_up", link=f"{key[0]}-{key[1]}")
        elif e.type == "capacity":
            self.link_cap[key] = int(math.floor(e.value * self.topology.links[key].availability + 1e-9))
        elif e.type == "latency":
            self.k.set_link_latency(key[0], key[1], e.value)
        if e.type != "latency":
            self._log_capacity(key)
        self._request_admission()

    def _abort_affected(self, key: tuple[int, int]) -> None:
        for oid, st in self.ops.items():
            if not st.started or st.end is not None or st.route is None:
                continue
            if st.sched.kind not in (ExecutionKind.REMOTE, ExecutionKind.MOVE):
                continue
            nodes = st.route.nodes
            pending = [(min(a, b), max(a, b)) for i, (a, b) in enumerate(zip(nodes, nodes[1:]))
                       if any(i not in p.delivered_hops for p in st.pairs)]
            if key not in pending or any(p.ready for p in st.pairs):
                continue
            self._abort(oid, key)

    def _abort(self, oid: int, key: tuple[int, int]) -> None:
        st = self.ops[oid]
        st.epoch += 1          # drop every scheduled callback of the aborted attempt
        for pair in st.pairs:
            halves = [pair.src_half, pair.dst_half] + [h for v in pair.halves_at.values() for h in v]
            self.k.discard(*[h for h in halves if h is not None])
        for res, amount in list(st.holds.items()):
            self._hold(oid, res, -amount)
        old = st.route
        st.started, st.start, st.pairs = False, None, []
        self.rt["aborted_operations"] += 1
        self._event(oid, "aborted", link=f"{key[0]}-{key[1]}")
        avoid = [k for k, up in self.link_up.items() if not up]
        alt = self.route_gen.avoiding(old.source, old.destination, excluded_links=avoid)
        if alt is not None and alt.nodes != old.nodes:
            ev_old = {"cost": math.inf, "max_utilization": math.inf, "route": old.short}
            ev_new = self._evaluate(oid, alt, alt.latency, alt.fidelity)
            self._record(oid, "link_failure", old, alt, ev_old, ev_new, [ev_new])
            st.route = alt
        st.ready_at = self.k.now()
        self.queue.append(oid)
        self._request_admission()

    # ---------------------------------------------------------------- stats
    def _statistics(self, plan: ExecutionPlan, wall: float) -> dict[str, Any]:
        stats = super()._statistics(plan, wall)
        stats.update({
            "runtime_policy": self.policy,
            "epr_success_probability": self.p_success,
            "runtime_makespan": stats["simulated_makespan"],
            "runtime_reroutes": len(self.decisions),
            "runtime_rerouted_operations": len({d.operation_id for d in self.decisions}),
            "runtime_decisions": [d.to_dict() for d in self.decisions],
            "runtime_reconsidered_operations": len(self._reconsidered),
            **self.rt,
        })
        # planned-vs-simulated timing comparisons are not meaningful under runtime adaptivity
        for k in ("late_operations", "early_operations", "timing_mismatches"):
            stats.pop(k, None)
        return stats

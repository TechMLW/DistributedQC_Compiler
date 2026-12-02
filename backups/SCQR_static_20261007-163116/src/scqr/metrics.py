"""Research metrics computed from a planning outcome (and optional backend results).

Definitions (all times in simulation time units):

* ``makespan`` / ``execution_time`` - latest end time in the execution plan;
* ``total_latency`` - sum of remote-operation durations (entanglement
  distribution + swapping + teleportation protocol);
* ``routing_overhead_hops`` / ``routing_overhead_latency`` - extra hops / link
  latency of reserved routes over the topology's shortest-hop route;
* ``peak_utilization`` - max committed utilization over all monitored
  resources (never > 1 by construction; ``capacity_violations`` counts
  committed violations found by the ledger audit and must be 0);
* ``projected_peak_utilization`` - max projected utilization seen by the
  detector (may exceed 1; hypothetical, before resolution);
* ``average_utilization`` - mean over monitored resources that carried any
  demand of their time-averaged committed utilization over ``[0, makespan)``;
* ``reroute_rate`` - rerouted remote operations / remote operations;
* ``reconsidered_operations`` - operations whose routes were re-evaluated (the
  selectivity measure: SCQR << global);
* ``max_queue_length`` - max number of operations simultaneously waiting
  (deferred) at any time;
* ``netsim_*`` - statistics of the discrete-event network simulation
  (``netsim_backend`` names the simulator: ``sequence`` or ``netsquid``).
"""

from __future__ import annotations

import math
from typing import Any

from scqr.circuit.dag import OperationDAG
from scqr.circuit.operations import OperationKind
from scqr.config import SCQRConfig
from scqr.hardware.topology import NetworkTopology
from scqr.resources.demand import resource_kind
from scqr.scheduling.plan import ExecutionKind
from scqr.scheduling.planner import PlanningOutcome


def resource_utilization(outcome: PlanningOutcome, horizon: float) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    ledger = outcome.ledger
    for r in ledger.resources:
        reservations = ledger.reservations(r)
        committed = [x for x in reservations if x.status.value == "committed"]
        if not committed or horizon <= 0:
            out[r] = {"peak": 0.0, "average": 0.0, "reservations": 0}
            continue
        out[r] = {"peak": ledger.peak(r, 0.0, horizon, include_tentative=False).utilization,
                  "average": ledger.average_utilization(r, 0.0, horizon, include_tentative=False),
                  "reservations": len(committed)}
    return out


def compute_metrics(outcome: PlanningOutcome, dag: OperationDAG, topology: NetworkTopology, cfg: SCQRConfig,
                    network_stats: dict[str, Any] | None = None, validation: dict[str, Any] | None = None,
                    stage_seconds: dict[str, float] | None = None) -> dict[str, Any]:
    plan = outcome.plan
    ops = list(dag)
    sched = plan.operations
    remote = [s for s in sched.values() if s.kind is ExecutionKind.REMOTE]
    local = [s for s in sched.values() if s.kind is ExecutionKind.LOCAL]
    moves = [s for s in sched.values() if s.kind is ExecutionKind.MOVE]
    makespan = plan.makespan
    monitored = set(cfg.congestion.monitored_resources)
    util = resource_utilization(outcome, makespan)
    mon = {r: v for r, v in util.items() if resource_kind(r) in monitored}
    used = [v for v in mon.values() if v["reservations"]]
    rerouted_ops = {d.operation_id for d in outcome.decisions if d.applied}
    deferred = [d for d in outcome.deferrals if d.defer_duration > 1e-9]
    overhead_hops = overhead_lat = 0.0
    fidelities = []
    for s in remote + moves:
        base = topology.hop_distance(s.route.source, s.route.destination)
        overhead_hops += s.route.hops - base
        shortest = min((r.latency for r in [s.initial_route, s.route] if r is not None), default=s.route.latency)
        overhead_lat += max(0.0, s.route.latency - shortest) if s.rerouted else 0.0
        fidelities.append(s.route.fidelity)
    levels: dict[str, int] = {}
    for e in outcome.congestion_events:
        levels[e.level.value] = levels.get(e.level.value, 0) + 1
    audit = outcome.ledger.audit()
    m: dict[str, Any] = {
        "policy": plan.policy,
        "total_operations": len(ops),
        "single_qubit_operations": sum(o.kind is OperationKind.SINGLE_QUBIT for o in ops),
        "two_qubit_operations": sum(o.kind is OperationKind.TWO_QUBIT for o in ops),
        "measurement_operations": sum(o.kind is OperationKind.MEASUREMENT for o in ops),
        "remote_operations": len(remote),
        "local_operations": len(local),
        "scheduling_windows": len(outcome.windows),
        "congestion_events": len(outcome.congestion_events),
        "congestion_events_by_level": levels,
        "peak_utilization": max((v["peak"] for v in mon.values()), default=0.0),
        "projected_peak_utilization": max((e.utilization for e in outcome.congestion_events), default=0.0),
        "average_utilization": (sum(v["average"] for v in used) / len(used)) if used else 0.0,
        "rerouted_operations": len(rerouted_ops),
        "reroute_actions": sum(d.applied for d in outcome.decisions),
        "capacity_reroutes": sum(d.applied and d.trigger == "capacity" for d in outcome.decisions),
        "reroute_rate": (len(rerouted_ops) / len(remote)) if remote else 0.0,
        "reconsidered_operations": len(outcome.reconsidered),
        "rejected_reroute_evaluations": sum(not d.applied for d in outcome.decisions),
        "deferred_operations": len(deferred),
        "total_defer_time": sum(d.defer_duration for d in deferred),
        "mean_defer_time": (sum(d.defer_duration for d in deferred) / len(deferred)) if deferred else 0.0,
        "max_queue_length": outcome.max_queue_length,
        "total_latency": sum(s.duration for s in remote),
        "routing_overhead_hops": overhead_hops,
        "routing_overhead_latency": overhead_lat,
        "makespan": makespan,
        "execution_time": makespan,
        "nominal_critical_path": dag.nominal_critical_path(),
        "capacity_violations": len(audit),
        "projected_capacity_violations": levels.get("CAPACITY_VIOLATION", 0),
        "repartition_events": len(outcome.repartition_events),
        "moved_qubits": len(moves),
        "epr_pairs_consumed": sum(int(s.timing.get("epr_pairs", 0)) * max(1, s.route.hops) for s in remote + moves),
        "mean_route_fidelity": (sum(fidelities) / len(fidelities)) if fidelities else 1.0,
        "min_route_fidelity": min(fidelities) if fidelities else 1.0,
        "route_cache_hits": outcome.route_cache.get("hits", 0),
        "route_cache_misses": outcome.route_cache.get("misses", 0),
    }
    if network_stats:
        m["netsim_backend"] = network_stats.get("backend")
        for key in ("runtime_seconds", "simulated_makespan", "events_processed", "mean_epr_fidelity",
                    "min_epr_fidelity", "max_analytic_fidelity_error", "timing_mismatches", "max_timing_deviation",
                    "early_operations", "late_operations",
                    "mean_end_deviation", "classical_messages", "qubit_transmissions", "entanglement_swaps"):
            if key in network_stats:
                m[f"netsim_{key}"] = network_stats[key]
        m["netsim_occupancy_violations"] = len(network_stats.get("occupancy_violations", []))
    if validation:
        m["validation_performed"] = validation.get("performed")
        m["validation_passed"] = validation.get("passed")
        m["validation_tvd"] = validation.get("tvd")
    for k, v in (stage_seconds or {}).items():
        m[f"time_{k}_s"] = v
    for k, v in list(m.items()):
        if isinstance(v, float) and math.isinf(v):
            m[k] = "inf"
    return m

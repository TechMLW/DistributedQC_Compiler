"""Scheduling, congestion-triggered selective rerouting, deferral and repartitioning."""

import pytest
from qiskit import QuantumCircuit

from scqr import SCQREngine
from scqr.demos import congestion_circuit, congestion_config, deferral_circuit, deferral_config
from scqr.errors import SchedulingError
from scqr.scheduling.plan import ExecutionKind

MODE = "routing_plus_schedule"


@pytest.fixture(scope="module")
def congestion_results():
    return SCQREngine(congestion_config(MODE)).compare(congestion_circuit())


def test_static_never_reroutes_and_defers(congestion_results):
    r = congestion_results["static"]
    assert r.metrics["rerouted_operations"] == 0
    assert r.metrics["deferred_operations"] >= 1      # second CX waits for link 0-2
    assert r.metrics["capacity_violations"] == 0
    assert r.metrics["peak_utilization"] <= 1.0


def test_scqr_selectively_reroutes_affected_operation(congestion_results):
    r = congestion_results["scqr"]
    assert r.metrics["congestion_events"] >= 1
    ev = next(e for e in r.congestion_events if e.resource == "link:0-2")
    assert sorted(ev.affected_operations) == [3, 4, 5]
    assert ev.utilization == pytest.approx(1.5) and ev.level.value == "CAPACITY_VIOLATION" and ev.hypothetical
    applied = r.rerouting_events
    assert len(applied) >= 1
    d = applied[0]
    assert d.operation_id in (3, 4, 5) and d.old_route == "0->2" and d.selected_route != "0->2"
    assert d.trigger_resource == "link:0-2" and d.utilization_before == pytest.approx(1.5)
    assert d.utilization_after == pytest.approx(1.0)
    assert d.cost_after < d.cost_before and len(d.candidate_routes) >= 3
    assert "selectively rerouted" in d.explain()
    # unrelated remote operation 7 (QPU1->QPU4) is not reconsidered by SCQR...
    assert 7 not in r.reconsidered_operations
    # ...but global rerouting reconsiders every pending remote operation of the window
    assert 7 in congestion_results["global"].reconsidered_operations
    assert r.metrics["deferred_operations"] == 0
    assert r.metrics["capacity_violations"] == 0
    # measured outcome on this scenario: SCQR avoids the deferral without lengthening the critical path,
    # and the detoured operation completes before static routing's deferred operation
    static = congestion_results["static"]
    assert r.metrics["makespan"] <= static.metrics["makespan"]
    deferred_static = next(s for s in static.scheduled_operations if s.deferred)
    rerouted_scqr = next(s for s in r.scheduled_operations if s.rerouted)
    assert rerouted_scqr.end < deferred_static.end
    # criticality-aware selection: the detoured operation is the least critical of the affected ones
    bl = r.operation_dag.bottom_level
    assert bl[rerouted_scqr.operation_id] == min(bl[o] for o in ev.affected_operations)


def test_unaffected_operations_keep_initial_route(congestion_results):
    r = congestion_results["scqr"]
    rerouted = {d.operation_id for d in r.rerouting_events}
    for s in r.scheduled_operations:
        if s.kind is ExecutionKind.REMOTE and s.operation_id not in rerouted:
            assert s.route.nodes == s.initial_route.nodes


def test_schedule_respects_dependencies_and_allows_concurrency(congestion_results):
    r = congestion_results["scqr"]
    plan = r.final_execution_plan
    assert plan.validate(r.operation_dag) == []
    s = {x.operation_id: x for x in r.scheduled_operations}
    assert s[0].start == s[1].start == s[2].start == 0         # H gates in parallel
    assert s[3].start >= s[0].end and s[4].start >= s[1].end   # CX after its H
    assert s[3].start < s[4].end and s[4].start < s[3].end     # remote CX overlap in time
    # ry(q5) waits for CX(q0,q5) (qubit dependency)
    assert s[8].start >= s[3].end


def test_deferral_when_no_alternative_exists():
    r = SCQREngine(deferral_config(MODE)).run(deferral_circuit())
    deferred = [d for d in r.deferred_operations if d.defer_duration > 0]
    assert len(deferred) == 1
    d = deferred[0]
    first = next(x for x in r.scheduled_operations if x.operation_id == 2)
    link_end = next(res["end_time"] for res in r.resource_reservations
                    if res["operation_id"] == 2 and res["resource_id"] == "link:0-1")
    assert d.operation_id == 3 and d.start == pytest.approx(link_end) and d.start > first.start
    assert r.metrics["max_queue_length"] == 1 and r.metrics["rerouted_operations"] == 0
    assert r.metrics["peak_utilization"] == pytest.approx(1.0)
    assert r.metrics["capacity_violations"] == 0
    assert any("deferred" in e.action for e in r.congestion_events)


def test_impossible_demand_raises_instead_of_violating():
    # a remote CX configured to need 2 concurrent EPR pairs can never fit on capacity-1 links
    cfg = deferral_config(MODE).with_overrides(
        {"timing.epr_pairs": {"cx": 2, "cz": 1, "ecr": 1, "swap": 2, "move": 1}})
    qc = QuantumCircuit(8)
    qc.cx(0, 2)
    with pytest.raises(SchedulingError, match="can never be placed"):
        SCQREngine(cfg).run(qc)


def test_capacity_outage_window_defers_operation():
    cfg = deferral_config(MODE)
    data = cfg.to_dict()
    data["network"]["links"][0]["capacity_windows"] = [{"start": 0, "end": 100, "capacity": 0}]
    qc = QuantumCircuit(8)
    qc.cx(0, 2)
    r = SCQREngine.from_config(data).run(qc)
    s = r.scheduled_operations[0]
    assert s.start == pytest.approx(100) and s.deferred


def test_global_and_scqr_never_commit_violations(congestion_results):
    for r in congestion_results.values():
        assert r.metrics["capacity_violations"] == 0
        for res in {x["resource_id"] for x in r.resource_reservations}:
            pass
        assert r.metrics["peak_utilization"] <= 1.0 + 1e-9


def _repartition_engine(enabled: bool):
    return SCQREngine.from_config({
        "simulation": {"seed": 3, "mode": MODE},
        "qpus": {"count": 3, "qubits_per_qpu": 3, "communication_qubits": 2},
        "network": {"topology": "explicit", "links": [
            {"source": 0, "target": 1, "capacity": 1, "latency": 5},
            {"source": 1, "target": 2, "capacity": 1, "latency": 5}]},
        "partitioning": {"method": "explicit", "assignment": {0: 0, 1: 2, 2: 2, 3: 1}},
        "scqr": {"repartitioning": enabled},
        "repartition": {"persistence_windows": 2, "min_gain": 0.5},
    })


def _repartition_circuit():
    qc = QuantumCircuit(4)
    for _ in range(6):
        qc.cx(0, 1)
        qc.cx(0, 2)
    return qc


def test_selective_repartitioning_moves_a_qubit():
    off = _repartition_engine(False).run(_repartition_circuit())
    on = _repartition_engine(True).run(_repartition_circuit())
    assert off.metrics["moved_qubits"] == 0 and off.final_mapping == off.initial_mapping
    assert on.metrics["repartition_events"] >= 1 and on.metrics["moved_qubits"] == 1
    ev = next(e for e in on.repartition_events if e.selected)
    sel = ev.selected[0]
    assert sel.logical_qubit == 0 and sel.target_qpu == 2 and sel.gain >= 0.5
    assert on.final_mapping["0"]["qpu"] == 2 and on.final_mapping["3"] == on.initial_mapping["3"]
    plan = on.final_execution_plan
    assert plan.mapping_changes and plan.mapping_changes[0].logical_qubit == 0
    move = next(s for s in on.scheduled_operations if s.kind is ExecutionKind.MOVE)
    later = [s for s in on.scheduled_operations if 0 in s.logical_qubits and s.window > move.window]
    assert later and all(s.start >= move.end for s in later)
    assert all(s.kind is ExecutionKind.LOCAL for s in later)       # q0 now colocated with q1, q2
    assert plan.validate(on.operation_dag) == []
    assert on.metrics["makespan"] < off.metrics["makespan"]

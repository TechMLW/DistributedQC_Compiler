"""Runtime execution with stochastic entanglement, link failures and online rerouting."""

import pytest

from scqr import SCQREngine
from scqr.backends import available_network_backends
from scqr.demos import congestion_circuit, congestion_config
from scqr.experiments.workloads import build_workload
from scqr.hardware.dynamics import LinkEvent, NetworkDynamics

pytestmark = pytest.mark.skipif(not available_network_backends()["sequence"], reason="SeQUeNCe not installed")


def _cfg(**over):
    return congestion_config("runtime_simulation").with_overrides(over)


def _check_sound(r):
    rt = r.runtime_statistics
    assert rt["operations_unfinished"] == [] and rt["occupancy_violations"] == []
    assert r.metrics["rt_occupancy_violations"] == 0


def test_deterministic_runtime_completes_without_violations():
    r = SCQREngine(_cfg()).run(congestion_circuit())
    _check_sound(r)
    rt = r.runtime_statistics
    assert rt["attempts"] == rt["epr_pairs_generated"] and rt["failed_attempts"] == 0
    # nothing deviates from the plan's assumptions, so no runtime rerouting is needed
    assert rt["runtime_reroutes"] == 0
    planned = {s.operation_id: s.route.nodes for s in r.scheduled_operations if s.route is not None}
    assert rt["runtime_makespan"] <= r.metrics["makespan"] + 1e-6 and planned


def test_stochastic_entanglement_is_seeded():
    a = SCQREngine(_cfg(**{"runtime.epr_success_probability": 0.25})).run(congestion_circuit()).runtime_statistics
    b = SCQREngine(_cfg(**{"runtime.epr_success_probability": 0.25})).run(congestion_circuit()).runtime_statistics
    assert a["runtime_makespan"] == b["runtime_makespan"] and a["attempts"] == b["attempts"]
    assert a["failed_attempts"] > 0 and a["attempts"] > a["epr_pairs_generated"]
    assert a["occupancy_violations"] == []


def test_announced_outage_static_waits_scqr_avoids():
    cfg = _cfg(**{"runtime.epr_success_probability": 0.5, "dynamics.events": [
        {"time": 30, "link": [0, 2], "type": "down"}, {"time": 500, "link": [0, 2], "type": "up"}]})
    res = SCQREngine(cfg).compare(congestion_circuit(), policies=("static", "scqr"))
    for r in res.values():
        _check_sound(r)
    assert res["scqr"].metrics["rt_makespan"] < res["static"].metrics["rt_makespan"]
    assert res["scqr"].metrics["rt_aborted_operations"] == 0      # it never started on the doomed link


def test_unannounced_failure_aborts_and_reroutes_in_flight_operations():
    eng = SCQREngine(_cfg(**{"runtime.epr_success_probability": 0.1}))
    prepared = eng.prepare(congestion_circuit())
    surprise = [LinkEvent(20.0, (0, 2), "down", None, "random_failure"),
                LinkEvent(600.0, (0, 2), "up", None, "random_failure")]
    prepared.dynamics = NetworkDynamics(prepared.topology, surprise)
    scqr = eng.run(prepared=prepared, policy="scqr")
    static = eng.run(prepared=prepared, policy="static")
    for r in (scqr, static):
        _check_sound(r)
    # the planner could not foresee the failure (random) ...
    assert any(s.route is not None and s.route.nodes == (0, 2) for s in scqr.scheduled_operations)
    # ... so at run time SCQR aborts the affected in-flight operations and reroutes them
    rt = scqr.runtime_statistics
    assert rt["aborted_operations"] >= 1 and rt["link_failures"] == 1
    failures = [d for d in rt["runtime_decisions"] if d["trigger"] == "link_failure"]
    assert failures and all("0->2" == d["old_route"] for d in failures)
    assert static.runtime_statistics["aborted_operations"] == 0          # static just keeps retrying
    assert scqr.metrics["rt_makespan"] < static.metrics["rt_makespan"]


def test_runtime_with_dynamic_circuit_and_random_failures():
    cfg = SCQREngine.from_config({
        "simulation": {"seed": 8, "mode": "runtime_simulation"},
        "qpus": {"count": 4, "qubits_per_qpu": 2, "communication_qubits": 4},
        "network": {"topology": "ring", "link_capacity": 2, "latency": 6},
        "partitioning": {"method": "round_robin"},
        "dynamics": {"random_failures": {"rate": 0.004, "mean_downtime": 60, "horizon": 3000}},
        "runtime": {"epr_success_probability": 0.3}})
    r = cfg.run(build_workload("dynamic_ghz", num_qubits=7))
    _check_sound(r)
    assert r.metrics["rt_attempts"] >= r.metrics["rt_failed_attempts"]

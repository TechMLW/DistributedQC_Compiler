"""Time-varying networks (link events, random failures) and streaming workloads."""

import math

import pytest
from qiskit import QuantumCircuit

from scqr import SCQREngine
from scqr.config import DynamicsConfig
from scqr.demos import congestion_circuit, congestion_config
from scqr.errors import ConfigurationError, SchedulingError
from scqr.hardware.dynamics import NetworkDynamics, merge_windows
from scqr.hardware.topology import Link, NetworkTopology, QPU
from scqr.seeding import SeedManager


def _line():
    return NetworkTopology([QPU(i, 2, 2) for i in range(3)], [Link(0, 1, 2, 5), Link(1, 2, 3, 7)])


def test_link_timeline_capacity_and_latency():
    d = NetworkDynamics.from_config(_line(), DynamicsConfig(events=[
        {"time": 10, "link": [1, 0], "type": "down"}, {"time": 30, "link": [0, 1], "type": "up"},
        {"time": 50, "link": [0, 1], "type": "capacity", "value": 1},
        {"time": 20, "link": [1, 2], "type": "latency", "value": 15}]), None)
    assert d.capacity_at(0, 1, 5) == 2 and d.capacity_at(0, 1, 10) == 0 and d.capacity_at(0, 1, 30) == 2
    assert d.capacity_at(0, 1, 60) == 1
    assert d.capacity_windows(0, 1) == [(10, 30, 0), (50, math.inf, 1)]
    assert d.latency_at(1, 2, 19.9) == 7 and d.latency_at(2, 1, 20) == 15
    assert d.max_latency(1, 2, 0, 25) == 15 and d.max_latency(1, 2, 0, 10) == 7
    assert d.summary()["total_link_downtime"] == 20
    with pytest.raises(ConfigurationError):
        NetworkDynamics.from_config(_line(), DynamicsConfig(events=[{"time": 1, "link": [0, 2], "type": "down"}]),
                                    None)


def test_merge_windows_takes_minimum():
    assert merge_windows(4, [(0, 10, 2)], [(5, 20, 0)]) == [(0, 5, 2), (5, 20, 0)]


def test_random_failures_are_seeded():
    cfg = DynamicsConfig(random_failures={"rate": 0.002, "mean_downtime": 50, "horizon": 5000})
    a = NetworkDynamics.from_config(_line(), cfg, SeedManager(3).generator("dynamics")).to_list()
    b = NetworkDynamics.from_config(_line(), cfg, SeedManager(3).generator("dynamics")).to_list()
    c = NetworkDynamics.from_config(_line(), cfg, SeedManager(4).generator("dynamics")).to_list()
    assert a == b and a != c and a
    assert all(e["source"] == "random_failure" for e in a)


def _outage_cfg(mode="network_simulation", **extra):
    return congestion_config(mode).with_overrides({"dynamics.events": [
        {"time": 0, "link": [0, 2], "type": "down"}, {"time": 400, "link": [0, 2], "type": "up"},
        {"time": 60, "link": [1, 2], "type": "latency", "value": 15}], **extra})


def test_outage_static_waits_scqr_reroutes():
    res = SCQREngine(_outage_cfg()).compare(congestion_circuit())
    static, scqr = res["static"], res["scqr"]
    direct = [s for s in static.scheduled_operations if s.route is not None and s.route.nodes == (0, 2)]
    assert direct and all(s.start >= 400 for s in direct)          # waited for the link to return
    assert all(s.route.nodes != (0, 2) or s.start >= 400 for s in scqr.scheduled_operations if s.route)
    assert scqr.metrics["makespan"] < static.metrics["makespan"]
    for r in res.values():
        assert r.metrics["capacity_violations"] == 0
        n = r.network_statistics
        assert n["late_operations"] == 0 and n["occupancy_violations"] == []   # conservative latency model


def test_permanent_outage_without_alternative_raises():
    from scqr.demos import deferral_circuit, deferral_config
    cfg = deferral_config("routing_plus_schedule").with_overrides(
        {"dynamics.events": [{"time": 0, "link": [0, 1], "type": "down"}]})
    with pytest.raises(SchedulingError):
        SCQREngine(cfg).run(deferral_circuit())


def test_dynamics_shared_by_all_policies_in_compare():
    cfg = congestion_config("routing_plus_schedule").with_overrides(
        {"dynamics.random_failures": {"rate": 0.003, "mean_downtime": 80, "horizon": 2000}})
    eng = SCQREngine(cfg)
    prepared = eng.prepare(congestion_circuit())
    assert prepared.dynamics is not None and prepared.dynamics.summary()["random_failures"] > 0
    for p in ("static", "scqr"):
        r = eng.run(prepared=prepared, policy=p)
        assert r.metrics["capacity_violations"] == 0


# ------------------------------------------------------------------ streams
def _stream_engine(mode="routing_plus_schedule"):
    return SCQREngine.from_config({
        "simulation": {"seed": 5, "mode": mode},
        "qpus": {"count": 5, "qubits_per_qpu": 4, "communication_qubits": 4},
        "network": {"topology": "random", "density": 0.6, "link_capacity": {"min": 1, "max": 3}},
        "validation": {"qiskit_shots": 1024}, "output": {"log_level": "ERROR"}})


def test_stream_admission_isolation_and_shared_capacity():
    eng = _stream_engine()
    jobs = eng.generate_jobs(6, 0.01, "communication_pairs", {"num_qubits": 8, "num_pairs": 10})
    again = eng.generate_jobs(6, 0.01, "communication_pairs", {"num_qubits": 8, "num_pairs": 10})
    assert [j.arrival for j in jobs] == [j.arrival for j in again]          # seeded arrivals
    assert all(a.workload == b.workload for a, b in zip(jobs, again))       # seeded circuits
    r = eng.run_stream(jobs, policy="scqr")
    assert r.metrics["jobs"] == 6 and r.metrics["capacity_violations"] == 0
    for j in r.jobs:
        assert j["admission"] >= j["arrival"] and j["first_start"] >= j["admission"] and j["end"] >= j["first_start"]
    # a physical slot is never used by two jobs at the same time
    by_slot: dict[str, list] = {}
    for j in r.jobs:
        for s in j["slots"]:
            by_slot.setdefault(s, []).append((j["admission"], j["end"]))
    for intervals in by_slot.values():
        intervals.sort()
        assert all(b[0] >= a[1] - 1e-9 for a, b in zip(intervals, intervals[1:]))
    ids = [s.operation_id for s in r.scheduled_operations]
    assert len(ids) == len(set(ids))


def test_stream_admission_waits_for_capacity():
    eng = SCQREngine.from_config({"simulation": {"mode": "routing_plus_schedule"},
                                  "qpus": {"count": 2, "qubits_per_qpu": 2},
                                  "network": {"topology": "line", "link_capacity": 2, "latency": 5}})
    qc = QuantumCircuit(4)
    qc.h(0)
    qc.cx(0, 3)
    r = eng.run_stream([(0.0, qc), (1.0, qc)])
    first, second = r.jobs
    assert second["admission"] == pytest.approx(first["end"]) and second["admission_wait"] > 0


def test_stream_full_mode_validates_and_simulates():
    eng = _stream_engine("full")
    jobs = eng.generate_jobs(3, 0.02, "dynamic_teleportation", {})
    res = eng.compare_stream(jobs, policies=("static", "scqr"))
    for r in res.values():
        assert r.metrics["validation_passed"]
        assert r.metrics["netsim_late_operations"] == 0 and r.metrics["netsim_occupancy_violations"] == 0
    assert res["static"].jobs[0]["arrival"] == res["scqr"].jobs[0]["arrival"]


def test_stream_result_serialization(tmp_path):
    eng = _stream_engine()
    r = eng.run_stream(eng.generate_jobs(3, 0.01, "ghz", {"num_qubits": 6}))
    files = r.save(tmp_path)
    assert files["jobs"].read_text().count("\n") == 4 and "stream policy" in r.summary()

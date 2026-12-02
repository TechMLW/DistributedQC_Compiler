import math

import pytest

from scqr.algorithm.congestion import CongestionDetector, CongestionLevel, UtilizationModel
from scqr.config import CongestionConfig, TimingConfig
from scqr.errors import CapacityViolationError, ConfigurationError
from scqr.hardware.topology import Link, NetworkTopology, QPU
from scqr.resources.demand import DemandModel, ResourceDemand, comm_resource, gate_resource, link_resource
from scqr.resources.ledger import CapacityProfile, CapacityWindowSpec, ReservationLedger, ReservationStatus
from scqr.routing.routes import make_route


def line3():
    return NetworkTopology([QPU(0, 2, 2), QPU(1, 2, 4), QPU(2, 2, 2)],
                           [Link(0, 1, 2, latency=5), Link(1, 2, 3, latency=7)])


def test_remote_timing_model_single_and_multi_hop():
    t = TimingConfig()
    dm = DemandModel(line3(), t)
    one = dm.remote_timing(make_route(dm.topology, (0, 1)), "cx")
    assert one.epr == t.epr_generation + 5 and one.swap == 0
    L = 5
    expected_gate = (2 * t.two_qubit_gate + 2 * t.measurement + 3 * t.single_qubit_gate + 2 * L
                     + 2 * t.classical_processing)
    assert one.gate == pytest.approx(expected_gate)
    two = dm.remote_timing(make_route(dm.topology, (0, 1, 2)), "cx")
    assert two.epr == t.epr_generation + 7          # hops generate in parallel -> slowest hop
    assert two.swap == t.entanglement_swap + 7      # swap result travels QPU1 -> QPU2
    assert two.total == pytest.approx(two.epr + two.swap + two.gate)


def test_remote_demand_records():
    dm = DemandModel(line3(), TimingConfig())
    demands, timing = dm.remote_demands(9, "cx", make_route(dm.topology, (0, 1, 2)), start=10.0)
    by_res = {d.resource_id: d for d in demands}
    assert set(by_res) == {link_resource(0, 1), link_resource(1, 2), comm_resource(0), comm_resource(2),
                           comm_resource(1)}
    assert by_res["link:0-1"].start_time == 10
    assert by_res["link:0-1"].end_time == 10 + TimingConfig().epr_generation + 5
    assert by_res["comm:0"].end_time == pytest.approx(10 + timing.total)
    assert by_res["comm:1"].demand == 2                     # both halves held during swapping
    assert all(d.operation_id == 9 for d in demands)
    swap_demands, _ = dm.remote_demands(1, "swap", make_route(dm.topology, (0, 1)), 0.0)
    assert {d.demand for d in swap_demands} == {2}          # SWAP consumes two EPR pairs
    full = DemandModel(line3(), TimingConfig(link_occupancy="operation"))
    d2, t2 = full.remote_demands(1, "cx", make_route(full.topology, (0, 1)), 0.0)
    assert next(d for d in d2 if d.resource_id == "link:0-1").end_time == pytest.approx(t2.total)
    assert dm.local_demands(1, 0, 0.0, 0.0) == []
    assert dm.local_demands(1, 0, 3.0, 2.0)[0].resource_id == gate_resource(0)


def _ledger(cap=2, windows=()):
    return ReservationLedger({"link:0-1": CapacityProfile(cap, list(windows))})


def _d(op, s, e, amt=1):
    return ResourceDemand(op, "link:0-1", s, e, amt)


def test_ledger_utilization_tentative_vs_committed():
    led = _ledger(2)
    r1 = led.reserve([_d(1, 0, 10)])
    assert r1[0].status is ReservationStatus.COMMITTED
    led.add_tentative([_d(2, 5, 15)])
    assert led.peak("link:0-1", 0, 20).utilization == pytest.approx(1.0)
    assert led.peak("link:0-1", 0, 20, include_tentative=False).utilization == pytest.approx(0.5)
    assert led.demand_at("link:0-1", 7) == 2 and led.demand_at("link:0-1", 12) == 1
    assert led.peak("link:0-1", 10, 15).utilization == pytest.approx(0.5)  # half-open intervals
    assert led.average_utilization("link:0-1", 0, 20) == pytest.approx((10 * 0.5 + 5 * 0.5 + 5 * 0.5) / 20)


def test_ledger_refuses_committed_capacity_violation():
    led = _ledger(1)
    led.reserve([_d(1, 0, 10)])
    with pytest.raises(CapacityViolationError):
        led.reserve([_d(2, 5, 8)])
    assert led.audit() == []
    # a tentative (hypothetical) violation is allowed for diagnostics but cannot be committed
    tent = led.add_tentative([_d(3, 5, 8)])
    assert led.peak("link:0-1", 5, 8).utilization == pytest.approx(2.0)
    with pytest.raises(CapacityViolationError):
        led.commit(tent)
    led.release(tent)
    assert led.peak("link:0-1", 5, 8).utilization == pytest.approx(1.0)
    assert led.next_release_times(["link:0-1"], 0) == [10]
    led.reserve([_d(4, 10, 12)])  # starts exactly when the first ends
    assert led.audit() == []


def test_time_varying_capacity():
    led = _ledger(2, [CapacityWindowSpec(20, 30, 0)])  # outage
    assert not led.fits([_d(1, 25, 26)])
    assert led.fits([_d(1, 10, 20)])
    assert math.isinf(led.peak("link:0-1", 18, 22, extra_demand=1).utilization)
    assert led.next_release_times(["link:0-1"], 0) == [20, 30]


def test_congestion_levels_default_and_configurable():
    m = UtilizationModel(CongestionConfig())
    assert m.classify(0.59) is CongestionLevel.NORMAL
    assert m.classify(0.60) is CongestionLevel.CONGESTED
    assert m.classify(0.99) is CongestionLevel.CONGESTED
    assert m.classify(1.00) is CongestionLevel.SATURATED
    assert m.classify(1.01) is CongestionLevel.CAPACITY_VIOLATION
    m2 = UtilizationModel(CongestionConfig(threshold=0.8, trigger=0.9))
    assert m2.classify(0.7) is CongestionLevel.NORMAL and not m2.triggers(0.85) and m2.triggers(0.9)
    with pytest.raises(ConfigurationError):
        CongestionConfig(monitored_resources=["bogus"]).validate()


def test_detector_reports_demand_and_affected_operations():
    led = ReservationLedger({"link:0-1": CapacityProfile(4), "comm:0": CapacityProfile(4)})
    led.reserve([_d(1, 0, 10)])
    pending = {2: led.add_tentative([_d(2, 0, 10, 1)]), 3: led.add_tentative([_d(3, 5, 10, 1)]),
               4: led.add_tentative([ResourceDemand(4, "comm:0", 0, 3, 1)])}
    det = CongestionDetector(UtilizationModel(CongestionConfig()))
    events = det.detect(led, pending, window=3)
    assert [e.resource for e in events] == ["link:0-1"]          # comm:0 at 0.25 is NORMAL
    e = events[0]
    assert e.utilization == pytest.approx(0.75) and e.level is CongestionLevel.CONGESTED
    assert e.previous_demand == 1 and e.new_demand == 3 and e.capacity == 4
    assert e.affected_operations == [2, 3] and e.committed_contributors == [1]
    assert e.hypothetical and "window 3" in e.explain()

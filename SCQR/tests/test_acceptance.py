"""First acceptance test (specification section 44), every stage asserted explicitly.

8-qubit Qiskit circuit -> parse actual gates -> operation DAG -> communication graph ->
partition onto 4 QPUs -> map logical qubits -> candidate routes -> schedule -> resource
demand -> congestion trigger -> affected operations -> selective reroute -> no committed
capacity violation -> final execution plan -> distributed (discrete-event) simulation -> results.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

from scqr import SCQREngine
from scqr.backends import available_network_backends
from scqr.circuit.operations import OperationKind
from scqr.scheduling.plan import ExecutionKind

ROOT = Path(__file__).resolve().parents[1]


def _circuit():
    spec = importlib.util.spec_from_file_location("acceptance_example", ROOT / "examples" / "acceptance.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["acceptance_example"] = mod
    spec.loader.exec_module(mod)
    return mod.build_circuit()


@pytest.mark.skipif(not any(available_network_backends().values()), reason="no network simulator installed")
def test_first_acceptance_pipeline():
    qc = _circuit()
    engine = SCQREngine.from_config(ROOT / "configs" / "acceptance.yaml")
    r = engine.run(qc)

    # parse actual gates (identity preserved, nothing collapsed)
    assert qc.num_qubits == 8
    assert [o.gate_type for o in r.operations[:8]] == ["h"] * 8
    assert sum(o.kind is OperationKind.TWO_QUBIT for o in r.operations) == 16
    assert len({o.operation_id for o in r.operations}) == len(r.operations) == len(qc.data)
    # DAG
    assert r.operation_dag.depth > 4 and r.final_execution_plan.validate(r.operation_dag) == []
    # communication graph (derived, keeps operation ids)
    g = r.logical_communication_graph
    assert g.weight(0, 1) == 2 and len(g.operations_between(0, 1)) == 2
    # partition onto 4 QPUs (communication-aware, capacity respected)
    assert set(r.initial_partition.values()) == {0, 1, 2, 3}
    assert all(list(r.initial_partition.values()).count(q) <= 2 for q in range(4))
    assert r.initial_partition[0] == r.initial_partition[1]       # strongly interacting pair colocated
    # mapping logical -> physical -> QPU
    for l, entry in r.initial_mapping.items():
        assert entry["physical"].startswith(f"QPU{entry['qpu']}:")
    # candidate routes, schedule, resource demand
    remote = [s for s in r.scheduled_operations if s.kind is ExecutionKind.REMOTE]
    assert len(remote) >= 8 and all(s.route is not None for s in remote)
    assert any(x["resource_id"].startswith("link:") for x in r.resource_reservations)
    # congestion trigger -> affected operations -> selective reroute
    assert r.metrics["congestion_events"] >= 1
    assert r.metrics["rerouted_operations"] >= 1
    d = r.rerouting_events[0]
    assert d.trigger_resource is not None and d.utilization_before >= 0.6
    event = next(e for e in r.congestion_events if e.event_id == d.trigger_event_id)
    assert d.operation_id in event.affected_operations
    assert d.selected_route != d.old_route and d.cost_after < d.cost_before
    # selectivity: every reconsidered operation was pending on a congested resource
    affected = {o for e in r.congestion_events for o in e.affected_operations}
    assert set(r.reconsidered_operations) <= affected
    # no committed capacity violation
    assert r.metrics["capacity_violations"] == 0 and r.metrics["peak_utilization"] <= 1.0
    # final execution plan
    assert r.final_execution_plan.makespan == r.metrics["makespan"] > 0
    # distributed simulation of the plan
    n = r.network_statistics
    assert n is not None and n["operations_unfinished"] == [] and n["late_operations"] == 0
    assert n["occupancy_violations"] == [] and n["epr_pairs_generated"] >= len(remote)
    # quantum correctness of the distributed program
    assert r.quantum_results["validation"]["passed"]
    # results
    assert "selectively rerouted" in r.explain()

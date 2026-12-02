"""Deterministic demonstration scenarios.

``congestion`` - 5 QPUs; QPU0 and QPU2 are joined by a constrained direct link
(capacity 2) and by two longer detours (via QPU1 and via QPU3). Three concurrent
CX gates QPU0 -> QPU2 would need 3 EPR-generation slots on the direct link
(projected U = 1.50 >= trigger 0.60); static routing must defer one of them.
SCQR identifies them as the affected operations, evaluates the alternatives
(QPU0->QPU1->QPU2, QPU0->QPU3->QPU2) with the SCQR objective and reroutes exactly
one of them, while an unrelated remote gate (QPU1 -> QPU4) is never reconsidered.

``deferral``   - 4 QPUs on a line with capacity-1 links. Two concurrent CX
gates need the same link and no alternative path exists, so SCQR must defer
one of them until the link is released (never exceeding capacity).
"""

from __future__ import annotations

from typing import Any

from qiskit import QuantumCircuit

from scqr.config import SCQRConfig


def congestion_config(mode: str = "full") -> SCQRConfig:
    return SCQRConfig.from_dict({
        "simulation": {"seed": 7, "mode": mode},
        "qpus": {"count": 5, "qubits_per_qpu": 3, "communication_qubits": 6},
        "network": {"topology": "explicit", "links": [
            {"source": 0, "target": 2, "capacity": 2, "latency": 5, "fidelity": 0.99},   # constrained direct link
            {"source": 0, "target": 1, "capacity": 4, "latency": 5, "fidelity": 0.99},
            {"source": 1, "target": 2, "capacity": 4, "latency": 5, "fidelity": 0.99},
            {"source": 0, "target": 3, "capacity": 4, "latency": 6, "fidelity": 0.99},
            {"source": 3, "target": 2, "capacity": 4, "latency": 6, "fidelity": 0.99},
            {"source": 1, "target": 4, "capacity": 4, "latency": 5, "fidelity": 0.99},
            {"source": 3, "target": 4, "capacity": 4, "latency": 5, "fidelity": 0.99},
        ]},
        "partitioning": {"method": "explicit",
                         "assignment": {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 2, 7: 2, 8: 3, 9: 3,
                                        10: 4, 11: 4}},
        "scqr": {"enabled": True, "selective": True},
    })


def congestion_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(12, name="congestion_demo")
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.cx(0, 5)       # op 3  QPU0 -> QPU2  }
    qc.cx(1, 6)       # op 4  QPU0 -> QPU2  } concurrent: all want link 0-2 (capacity 2)
    qc.cx(2, 7)       # op 5  QPU0 -> QPU2  }
    qc.x(3)
    qc.cx(3, 10)      # op 7  QPU1 -> QPU4  unrelated remote operation
    qc.ry(0.3, 5)
    qc.cx(5, 8)       # op 9  QPU2 -> QPU3
    qc.cz(6, 11)      # op 10 QPU2 -> QPU4
    qc.measure_all()
    return qc


def deferral_config(mode: str = "full") -> SCQRConfig:
    return SCQRConfig.from_dict({
        "simulation": {"seed": 11, "mode": mode},
        "qpus": {"count": 4, "qubits_per_qpu": 2, "communication_qubits": 4},
        "network": {"topology": "explicit", "links": [
            {"source": 0, "target": 1, "capacity": 1, "latency": 5, "fidelity": 0.99},
            {"source": 1, "target": 2, "capacity": 1, "latency": 5, "fidelity": 0.99},
            {"source": 2, "target": 3, "capacity": 1, "latency": 5, "fidelity": 0.99},
        ]},
        "partitioning": {"method": "explicit", "assignment": {0: 0, 1: 0, 2: 1, 3: 1, 4: 2, 5: 2, 6: 3, 7: 3}},
        "scqr": {"enabled": True, "selective": True},
    })


def deferral_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(8, name="deferral_demo")
    qc.h(0)
    qc.h(1)
    qc.cx(0, 2)       # QPU0 -> QPU1 } both need link 0-1 (capacity 1); the line has no alternative path
    qc.cx(1, 3)       # QPU0 -> QPU1 }
    qc.cx(4, 6)       # QPU2 -> QPU3  independent
    qc.measure_all()
    return qc


SCENARIOS: dict[str, dict[str, Any]] = {
    "congestion": {"config": congestion_config, "circuit": congestion_circuit},
    "deferral": {"config": deferral_config, "circuit": deferral_circuit},
}


def narrate(result) -> str:
    """Step-by-step narrative: request -> route -> demand -> trigger -> affected -> alternatives -> outcome."""
    out = [f"=== SCQR demo: policy={result.policy}, seed={result.seed} ===", "", "Topology:",
           result.topology.describe(), "", f"Initial mapping: {result.initial_mapping}", ""]
    out.append("Remote operations (requested route -> reserved route):")
    for s in result.scheduled_operations:
        if s.kind.value == "remote":
            out.append(f"  op {s.operation_id:>2} {s.label:<14} QPU{s.qpus[0]}->QPU{s.qpus[1]}  "
                       f"initial {s.initial_route.short:<8} reserved {s.route.short:<8} "
                       f"start {s.start:>6g} end {s.end:>6g}" + ("  [DEFERRED]" if s.deferred else ""))
    out.append("")
    out.append("Resource demand of remote operations (per resource):")
    for r in result.resource_reservations:
        if r["resource_id"].startswith(("link", "comm")):
            out.append(f"  op {r['operation_id']:>2} {r['resource_id']:<9} [{r['start_time']:g}, {r['end_time']:g}) "
                       f"demand {r['demand']:g}  ({r['role']})")
    out.append("")
    out.append("Congestion events:")
    out += [f"  {e.explain()}" for e in result.congestion_events] or ["  none"]
    out.append("")
    out.append("Rerouting decisions:")
    for d in result.rerouting_decisions:
        out.append("-" * 72)
        out.append(d.explain())
        out.append("Candidates evaluated:")
        for c in d.candidate_costs:
            out.append(f"    {c['route']:<10} cost {c['cost']:.3f}  maxU {c['max_utilization']:.2f}  "
                       f"feasible {c['feasible']}  {c['reason']}")
    if not result.rerouting_decisions:
        out.append("  none")
    out.append("")
    out.append("Deferred operations:")
    deferred = [d for d in result.deferred_operations if d.defer_duration > 0]
    out += [f"  op {d.operation_id} {d.label}: ready t={d.ready:g}, started t={d.start:g} "
            f"(waited {d.defer_duration:g}, {d.retries} placement attempts) because {d.blocking}"
            for d in deferred] or ["  none"]
    out.append("")
    m = result.metrics
    out.append(f"Peak committed utilization: {m['peak_utilization']:.2f}   capacity violations: "
               f"{m['capacity_violations']}   makespan: {m['makespan']:g}")
    if result.quantum_results:
        v = result.quantum_results["validation"]
        out.append(f"Qiskit validation: passed={v['passed']} TVD={v['tvd']} (threshold {v['threshold']})")
    if result.network_statistics:
        n = result.network_statistics
        out.append(f"Network simulation ({n['backend']}): simulated makespan {n['simulated_makespan']:g} "
                   f"(planned {n['planned_makespan']:g}), {n['operations_completed']} operations completed, "
                   f"{n['events_processed']} events, {n['epr_pairs_generated']} EPR pairs, "
                   f"{n['entanglement_swaps']} swaps, mean end-to-end EPR fidelity {n['mean_epr_fidelity']:.4f}, "
                   f"occupancy violations {len(n['occupancy_violations'])}")
    for note in result.notes:
        out.append(f"NOTE: {note}")
    return "\n".join(out)

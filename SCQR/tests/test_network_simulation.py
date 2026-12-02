"""Discrete-event network simulation of execution plans (SeQUeNCe; NetSquid when installed)."""

import math

import pytest
from qiskit import QuantumCircuit

from scqr import SCQREngine
from scqr.backends import available_network_backends, resolve_network_backend
from scqr.demos import congestion_circuit, congestion_config, deferral_circuit, deferral_config
from scqr.errors import BackendUnavailableError

HAVE_SEQUENCE = available_network_backends()["sequence"]
HAVE_NETSQUID = available_network_backends()["netsquid"]
needs_sequence = pytest.mark.skipif(not HAVE_SEQUENCE, reason="SeQUeNCe not installed")


def _run(cfg_fn, circuit_fn, backend="sequence", **over):
    cfg = cfg_fn("network_simulation").with_overrides({"network_simulation.backend": backend, **over})
    return SCQREngine(cfg).run(circuit_fn())


@needs_sequence
def test_replay_matches_plan_and_respects_capacity():
    r = _run(congestion_config, congestion_circuit)
    n = r.network_statistics
    assert n["backend"] == "sequence"
    assert n["operations_unfinished"] == [] and n["operations_completed"] == len(r.scheduled_operations)
    assert n["late_operations"] == 0 and n["simulated_makespan"] <= n["planned_makespan"] + 1e-6
    assert n["simulated_makespan"] == pytest.approx(r.metrics["makespan"])  # equal-latency hops: exact
    assert n["occupancy_violations"] == []
    for res, peak in n["link_peak_generation"].items():
        a, b = (int(x) for x in res.split(":")[1].split("-"))
        assert peak <= r.topology.link(a, b).effective_capacity
    assert n["epr_pairs_generated"] == n["qubit_transmissions"] > 0 and n["entanglement_swaps"] >= 1
    assert n["events_processed"] > 0 and r.metrics["netsim_backend"] == "sequence"


@needs_sequence
def test_measured_epr_fidelity_matches_werner_model():
    over = {"network.links": [
        {"source": 0, "target": 1, "capacity": 2, "latency": 5, "fidelity": 0.95, "error_rate": 0.02},
        {"source": 1, "target": 2, "capacity": 2, "latency": 9, "fidelity": 0.97, "error_rate": 0.01},
        {"source": 2, "target": 3, "capacity": 2, "latency": 4, "fidelity": 0.99}]}
    cfg = deferral_config("network_simulation").with_overrides(over)
    qc = QuantumCircuit(8)
    qc.cx(0, 6)   # QPU0 -> QPU3: three hops, two entanglement swaps, unequal latencies
    qc.cx(1, 2)   # single hop
    r = SCQREngine(cfg).run(qc)
    n = r.network_statistics
    assert n["max_analytic_fidelity_error"] < 1e-9
    w = lambda f, p: (4 * f - 1) / 3 * (1 - p)
    expected = 0.25 + 0.75 * w(0.95, 0.02) * w(0.97, 0.01) * w(0.99, 0.0)
    assert n["min_epr_fidelity"] == pytest.approx(expected)
    assert n["late_operations"] == 0
    assert n["early_operations"] >= 1   # repeaters swap before the slowest hop finishes


@needs_sequence
def test_deferred_plan_replay_keeps_link_capacity():
    r = _run(deferral_config, deferral_circuit)
    n = r.network_statistics
    assert n["link_peak_generation"]["link:0-1"] == 1 and n["occupancy_violations"] == []
    deferred = next(o for o in n["operations"] if o["operation_id"] == 3)
    first_link_release = next(x["end_time"] for x in r.resource_reservations
                              if x["operation_id"] == 2 and x["resource_id"] == "link:0-1")
    # the deferred operation starts exactly when the first one's EPR generation releases the link
    assert deferred["simulated_start"] == pytest.approx(first_link_release)


@needs_sequence
def test_swap_and_move_operations_complete():
    cfg = SCQREngine.from_config({
        "simulation": {"seed": 3, "mode": "network_simulation"},
        "qpus": {"count": 3, "qubits_per_qpu": 3, "communication_qubits": 4},
        "network": {"topology": "explicit", "links": [{"source": 0, "target": 1, "capacity": 2, "latency": 5},
                                                      {"source": 1, "target": 2, "capacity": 2, "latency": 5}]},
        "partitioning": {"method": "explicit", "assignment": {0: 0, 1: 2, 2: 2, 3: 1}},
        "scqr": {"repartitioning": True},
        "network_simulation": {"backend": "sequence"},
    })
    qc = QuantumCircuit(4)
    qc.swap(0, 3)
    for _ in range(5):
        qc.cx(3, 1)
        qc.cx(3, 2)
    r = cfg.run(qc)
    n = r.network_statistics
    assert n["operations_unfinished"] == [] and n["late_operations"] == 0
    kinds = {o["kind"] for o in n["operations"]}
    assert "remote" in kinds
    if r.metrics["moved_qubits"]:
        assert "move" in kinds


@needs_sequence
def test_memory_decoherence_reduces_fidelity():
    base = _run(congestion_config, congestion_circuit).network_statistics["mean_epr_fidelity"]
    noisy = _run(congestion_config, congestion_circuit,
                 **{"network_simulation.memory_coherence_time": 100.0}).network_statistics["mean_epr_fidelity"]
    assert noisy < base


@needs_sequence
def test_ket_formalism_rejects_mixed_states_and_global_state_is_restored():
    from sequence.kernel.quantum_manager import QuantumManager
    before = QuantumManager.get_active_formalism()
    with pytest.raises(BackendUnavailableError, match="ket"):
        _run(congestion_config, congestion_circuit, **{"network_simulation.formalism": "ket_vector"})
    assert QuantumManager.get_active_formalism() == before


@needs_sequence
def test_full_mode_runs_both_validations():
    r = SCQREngine(congestion_config("full")).run(congestion_circuit())
    assert r.quantum_results["validation"]["passed"]
    assert r.network_statistics is not None and r.metrics["netsim_late_operations"] == 0
    assert math.isfinite(r.metrics["time_network_simulation_s"])


def test_backend_resolution():
    if HAVE_NETSQUID:
        assert resolve_network_backend("auto") == "netsquid"
    elif HAVE_SEQUENCE:
        assert resolve_network_backend("auto") == "sequence"
    if not HAVE_NETSQUID:
        with pytest.raises(BackendUnavailableError, match="netsquid"):
            resolve_network_backend("netsquid")
        with pytest.raises(BackendUnavailableError):
            SCQREngine(congestion_config("netsquid")).run(congestion_circuit())


@pytest.mark.netsquid
@pytest.mark.skipif(not HAVE_NETSQUID, reason="NetSquid not installed (registration required)")
def test_netsquid_kernel_matches_sequence():
    """Verifies the (otherwise unverified) NetSquid kernel against the SeQUeNCe kernel."""
    ns_run = _run(congestion_config, congestion_circuit, backend="netsquid").network_statistics
    assert ns_run["backend"] == "netsquid"
    assert ns_run["operations_unfinished"] == [] and ns_run["late_operations"] == 0
    assert ns_run["occupancy_violations"] == []
    assert ns_run["max_analytic_fidelity_error"] < 1e-6
    if HAVE_SEQUENCE:
        seq_run = _run(congestion_config, congestion_circuit, backend="sequence").network_statistics
        assert ns_run["simulated_makespan"] == pytest.approx(seq_run["simulated_makespan"])

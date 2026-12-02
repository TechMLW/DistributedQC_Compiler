"""Many circuits: loading, independent batches, concurrent execution, scalable validation."""

import json
from pathlib import Path

import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import QFTGate
from qiskit.circuit.random import random_circuit

from scqr import SCQREngine
from scqr.cli import main
from scqr.errors import CircuitParseError, NoCircuitDefinedError
from scqr.experiments.workloads import load_circuit_file, load_circuits, load_circuits_from_file
from scqr.validation.compositional import check_plan_structure, verify_gadget

ROOT = Path(__file__).resolve().parents[1]
FAST = {"simulation.mode": "routing_plus_schedule", "output.log_level": "ERROR"}


def _engine(**over):
    return SCQREngine.from_config(ROOT / "configs" / "default.yaml", overrides={**FAST, **over})


# ------------------------------------------------------------------ loading
def test_load_directory_glob_and_multi_circuit_file(tmp_path):
    cs = load_circuits([ROOT / "examples" / "circuits"])
    assert {c.name for c in cs} == {"ghz5", "adder_like", "feedforward", "qaoa_ring"}
    multi = load_circuits_from_file(ROOT / "examples" / "multi_circuits.py")
    assert [c.name for c in multi][:2] == ["multi_circuits:bell_chain", "multi_circuits:qft6"]
    assert isinstance(multi[-1].workload, list)                      # an operation list counts as one circuit
    globbed = load_circuits(str(ROOT / "examples" / "*.py"))
    assert "basic" in {c.name for c in globbed} and not any(c.name == "stream_jobs" for c in globbed)
    with pytest.raises(NoCircuitDefinedError):
        load_circuits(ROOT / "examples" / "stream_jobs.py")           # explicitly named script: error
    with pytest.raises(CircuitParseError, match="defines 5 circuits"):
        load_circuit_file(ROOT / "examples" / "multi_circuits.py")
    bad = tmp_path / "broken.qasm"
    bad.write_text("OPENQASM 2.0; qreg q[2]; nonsense;")
    with pytest.raises(CircuitParseError, match="cannot load OpenQASM"):
        load_circuits(tmp_path)                                       # broken circuits are never silently skipped
    (tmp_path / "a.qasm").write_text('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0];\n')
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.qasm").write_text('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\nx q[0];\n')
    bad.unlink()
    names = [c.name for c in load_circuits(tmp_path, recursive=True)]
    assert sorted(names) == ["a", "a#1"]                              # duplicate names are made unique


# ------------------------------------------------------------------ engine
def _diverse():
    big = QuantumCircuit(20)
    for i in range(20):
        big.cx(i, (i + 7) % 20)
    big.measure_all()
    q = QuantumCircuit(5)
    q.append(QFTGate(5), range(5))
    q.measure_all()
    return [("qft5", q), ("random", random_circuit(6, 5, measure=True, seed=2)),
            ("cond", random_circuit(5, 4, measure=True, conditional=True, seed=3)), ("wide20", big),
            ("ops", [("h", [0]), ("cx", [0, 3])])]


def test_run_many_compares_every_circuit_and_isolates_failures():
    circuits = _diverse() + [("bad", QuantumCircuit(0))]
    batch = _engine().compare_many(circuits)
    assert [e.name for e in batch.entries] == ["qft5", "random", "cond", "wide20", "ops", "bad"]
    assert [e.name for e in batch.failed] == ["bad"] and len(batch.succeeded) == 5
    table = batch.table()
    assert set(table[table.status == "ok"].policy) == {"static", "global", "scqr"}
    assert (table[table.status == "ok"].capacity_violations == 0).all()
    assert any("auto-scaled qpus.count" in n for n in batch["wide20"]["scqr"].notes)
    assert "FAILED bad" in batch.summary()


def test_run_together_shares_one_system():
    circuits = [c for c in _diverse() if c[0] != "wide20"]
    r = _engine().run_together(circuits, arrivals=[0, 10, 20, 30])
    assert [j["name"] for j in r.jobs] == ["qft5", "random", "cond", "ops"]
    assert [j["arrival"] for j in r.jobs] == [0, 10, 20, 30]
    assert r.metrics["jobs"] == 4 and r.metrics["capacity_violations"] == 0
    res = _engine().run_together(circuits, policies=["static", "scqr"])
    assert set(res) == {"static", "scqr"}


def test_auto_scale_can_be_disabled():
    from scqr.errors import PartitioningError
    wide = dict(_diverse())["wide20"]
    with pytest.raises(PartitioningError):
        _engine(**{"qpus.auto_scale": False}).run(wide)


# --------------------------------------------------------------- validation
def test_every_gadget_is_verified():
    for gate in ("cx", "cz", "ecr", "swap", "move"):
        for hops in (1, 2):
            assert verify_gadget(gate, hops).passed


def test_gadget_verification_catches_a_broken_gadget(monkeypatch):
    from scqr.backends.qiskit_routed import RoutedCircuitBuilder
    original = RoutedCircuitBuilder._remote_cx

    def broken(self, ctrl, tgt, nodes, pair_index=0, gate="cx"):
        original(self, ctrl, tgt, nodes, pair_index, gate)
        self._qc.z(ctrl)                       # a stray phase: the gadget no longer implements CX
    monkeypatch.setattr(RoutedCircuitBuilder, "_remote_cx", broken)
    verify_gadget.cache_clear()
    try:
        assert not verify_gadget("cx", 1, seed=99).passed
    finally:
        verify_gadget.cache_clear()


def test_compositional_validation_scales_and_detects_bad_plans():
    wide = random_circuit(16, 8, measure=True, seed=8)
    r = _engine(**{"simulation.mode": "qiskit_simulation"}).run(wide)
    v = r.quantum_results["validation"]
    assert v["level"] == "compositional" and v["passed"]
    assert v["compositional"]["gadgets"] and not v["compositional"]["structural_problems"]
    plan, dag = r.final_execution_plan, r.operation_dag
    assert check_plan_structure(plan, dag) == []
    victim = next(s for s in plan.operations.values() if s.kind.value == "local" and len(s.physical_qubits) == 1)
    victim.physical_qubits = ("QPU9:p9",)          # wrong placement must be reported
    assert any("runs on" in p for p in check_plan_structure(plan, dag))


def test_strategy_simulation_and_compositional_can_be_forced():
    qc = QuantumCircuit(4)
    qc.h(0)
    qc.cx(0, 3)
    qc.measure_all()
    sim = _engine(**{"simulation.mode": "qiskit_simulation", "qpus.qubits_per_qpu": 2}).run(qc)
    assert sim.quantum_results["validation"]["level"] == "simulation"
    comp = _engine(**{"simulation.mode": "qiskit_simulation", "qpus.qubits_per_qpu": 2,
                      "validation.strategy": "compositional"}).run(qc)
    assert comp.quantum_results["validation"]["level"] == "compositional"


# ------------------------------------------------------------------ CLI / experiments / web
def test_cli_many_circuits_and_together(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["--log-level", "ERROR", "run", "--circuit", "examples/circuits", "examples/bell.py",
                 "--mode", "routing_plus_schedule", "--policy", "all", "--output", str(tmp_path / "b")]) == 0
    out = capsys.readouterr().out
    assert "batch: 5 circuits (5 ok, 0 failed)" in out
    rows = (tmp_path / "b" / "batch_summary.csv").read_text().splitlines()
    assert len(rows) == 1 + 5 * 3
    assert main(["--log-level", "ERROR", "run", "--circuit", "examples/circuits/*.qasm", "--together",
                 "--arrival-gap", "25", "--mode", "routing_plus_schedule"]) == 0
    out = capsys.readouterr().out
    assert "stream policy=" in out and "ghz5" in out and "adder_like" in out


def test_experiment_on_circuit_files(tmp_path):
    from scqr.experiments.runner import ExperimentConfig, ExperimentRunner
    import pandas as pd
    cfg = ExperimentConfig.from_yaml(ROOT / "experiments" / "my_circuits.yaml")
    cfg.runs = 1
    out = ExperimentRunner(cfg).run(output_dir=tmp_path / "e", progress=False)
    runs = pd.read_csv(out / "runs.csv")
    assert set(runs.status) == {"ok"} and runs.circuit.nunique() == 9
    summary = pd.read_csv(out / "summary.csv")
    assert "circuit" in summary.columns and len(summary) == 9 * 3


def test_dashboard_multi_source():
    from scqr.web.server import options, run_request
    files = {c["file"] for c in options()["circuit_files"]}
    assert "circuits/ghz5.qasm" in files and "multi_circuits.py" in files
    p = run_request({"source": {"type": "multi", "files": ["circuits/ghz5.qasm", "multi_circuits.py"],
                                "names": ["ghz5", "multi_circuits:qft6"],
                                "qasm": 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0];\ncx q[0],q[1];'},
                     "config": {"qpus.qubits_per_qpu": 2}, "policies": ["static", "scqr"]})
    assert p["kind"] == "batch" and [c["name"] for c in p["circuits"]] == ["ghz5", "multi_circuits:qft6", "qasm1"]
    json.dumps(p, allow_nan=False)
    t = run_request({"source": {"type": "multi", "files": ["circuits/ghz5.qasm", "circuits/adder_like.qasm"],
                                "together": True, "arrival_gap": 20}, "config": {"qpus.qubits_per_qpu": 3},
                     "policies": ["scqr"]})
    assert t["kind"] == "stream" and [j["name"] for j in t["results"]["scqr"]["jobs"]] == ["ghz5", "adder_like"]
    with pytest.raises(Exception, match="outside the examples"):
        run_request({"source": {"type": "multi", "files": ["../configs/default.yaml"]}})

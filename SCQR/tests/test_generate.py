"""Circuit generation commands and the `custom` property-driven workload."""

import numpy as np
import pytest
from qiskit import QuantumCircuit

from scqr import SCQREngine
from scqr.cli import main
from scqr.experiments.workloads import build_workload, load_circuits


def _pairs(qc):
    return [tuple(qc.find_bit(q).index for q in ci.qubits) for ci in qc.data if ci.operation.num_qubits == 2
            and ci.operation.name != "barrier"]


@pytest.mark.parametrize("pattern", ["random", "nearest", "all_to_all", "clustered", "hub", "bipartite"])
def test_custom_patterns_have_the_requested_structure(pattern):
    qc = build_workload("custom", np.random.default_rng(1), num_qubits=12, two_qubit_gates=40, pattern=pattern,
                        clusters=3, cross_fraction=0.0, hubs=1)
    pairs = _pairs(qc)
    assert len(pairs) == 40 and qc.num_qubits == 12
    if pattern == "nearest":
        assert all(abs(a - b) in (1, 11) for a, b in pairs)
    if pattern == "hub":
        assert all(0 in p for p in pairs)
    if pattern == "bipartite":
        assert all((a < 6) != (b < 6) for a, b in pairs)
    if pattern == "clustered":   # cross_fraction=0 -> every gate stays inside its group
        groups = np.array_split(np.arange(12), 3)
        group = {int(q): g for g, m in enumerate(groups) for q in m}
        assert all(group[a] == group[b] for a, b in pairs)


def test_custom_concurrency_gates_and_dynamics():
    par = build_workload("custom", np.random.default_rng(2), num_qubits=10, two_qubit_gates=30, parallel=True)
    seq = build_workload("custom", np.random.default_rng(2), num_qubits=10, two_qubit_gates=30, parallel=False)
    assert par.depth() < seq.depth()                      # packed layers -> more concurrency
    mix = build_workload("custom", np.random.default_rng(3), gates="cx,cz,swap,ecr", two_qubit_gates=60)
    assert {ci.operation.name for ci in mix.data} >= {"cx", "cz", "swap", "ecr"}
    dyn = build_workload("custom", np.random.default_rng(4), num_qubits=8, two_qubit_gates=20,
                         conditional_fraction=0.5)
    assert sum(ci.operation.name == "if_else" for ci in dyn.data) == 10
    with pytest.raises(Exception):
        build_workload("custom", pattern="spiral")


def test_generate_commands_write_loadable_reproducible_files(tmp_path, capsys):
    out = tmp_path / "gen"
    assert main(["generate", "--workload", "random", "--param", "num_qubits=6", "--count", "2", "--seed", "1",
                 "--out", str(out)]) == 0
    assert main(["generate-custom", "--pattern", "hub", "--qubits", "8", "--two-qubit-gates", "12",
                 "--conditional-fraction", "0.25", "--out", str(out), "--seed", "1"]) == 0
    assert main(["generate", "--workload", "dynamic_ghz", "--out", str(out)]) == 0   # needs the .qpy fallback
    names = sorted(p.name for p in out.iterdir())
    assert names == ["dynamic_ghz.qpy", "hub_8q_12g.qasm", "random_00.qasm", "random_01.qasm"]
    circuits = load_circuits(out)
    assert len(circuits) == 4
    a, b = (out / "random_00.qasm").read_text(), (out / "random_01.qasm").read_text()
    assert a != b                                        # different circuits within one call
    again = tmp_path / "again"
    main(["generate", "--workload", "random", "--param", "num_qubits=6", "--count", "2", "--seed", "1",
          "--out", str(again)])
    assert (again / "random_00.qasm").read_text() == a   # same seed -> same circuits
    assert main(["generate", "--workload", "random", "--count", "1", "--seed", "1", "--out", str(out)]) == 0
    assert main(["generate", "--workload", "random", "--count", "1", "--seed", "1", "--out", str(out)]) == 2
    assert "exists" in capsys.readouterr().err           # never overwrites silently
    assert main(["generate", "--workload", "random", "--param", "bogus=1", "--out", str(out)]) == 2


def test_swaps_are_decomposed_when_links_cannot_carry_two_pairs():
    qc = QuantumCircuit(4)
    qc.h(0)
    qc.swap(0, 3)
    qc.measure_all()
    eng = SCQREngine.from_config({"simulation": {"mode": "qiskit_simulation"},
                                  "qpus": {"count": 2, "qubits_per_qpu": 2},
                                  "network": {"topology": "line", "link_capacity": 1, "latency": 5},
                                  "partitioning": {"method": "explicit", "assignment": {0: 0, 1: 0, 2: 1, 3: 1}},
                                  "output": {"log_level": "ERROR"}})
    r = eng.run(qc)
    assert [o.gate_type for o in r.operations if o.decomposed_from == "swap"] == ["cx", "cx", "cx"]
    assert any("SWAP gates were decomposed" in n for n in r.notes)
    assert r.quantum_results["validation"]["passed"]
    wide = SCQREngine.from_config({"simulation": {"mode": "routing_plus_schedule"},
                                   "qpus": {"count": 2, "qubits_per_qpu": 2},
                                   "network": {"topology": "line", "link_capacity": 2, "latency": 5},
                                   "output": {"log_level": "ERROR"}}).run(qc)
    assert any(o.gate_type == "swap" for o in wide.operations)   # capacity 2: SWAP kept as one remote gate


def test_package_main_is_guarded():
    import scqr.__main__ as m   # importing must not run the CLI (spawned validation children import it)
    assert hasattr(m, "main")

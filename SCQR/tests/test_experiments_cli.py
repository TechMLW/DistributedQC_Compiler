"""Experiment framework, workloads, CLI and visualization."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scqr.cli import main
from scqr.errors import ConfigurationError
from scqr.experiments.runner import ExperimentConfig, ExperimentRunner
from scqr.experiments.workloads import available_workloads, build_workload, load_circuit_file

ROOT = Path(__file__).resolve().parents[1]


def _exp(tmp_path, **over):
    data = {"experiment": {
        "name": "t", "master_seed": 9, "runs": 2, "methods": ["static", "scqr"], "mode": "routing_plus_schedule",
        "results_dir": str(tmp_path / "results"), "save_traces": True,
        "base_config": {"qpus": {"count": 4, "qubits_per_qpu": 3, "communication_qubits": 4},
                        "network": {"topology": "random", "density": 0.6, "link_capacity": {"min": 1, "max": 2}},
                        "output": {"log_level": "ERROR"}},
        "workload": {"name": "communication_pairs", "params": {"num_qubits": 10, "num_pairs": 10}},
        "sweep": {"qpus.count": [4], "workload.num_pairs": [6, 10]}, **over}}
    return ExperimentConfig.from_dict(data)


def test_workload_registry_and_generators():
    assert {"bell", "ghz", "teleportation", "qft", "adder", "qaoa", "variational", "random",
            "communication_pairs"} <= set(available_workloads())
    qc = build_workload("communication_pairs", np.random.default_rng(0), num_qubits=10, num_pairs=50)
    assert sum(ci.operation.name == "cx" for ci in qc.data) == 50
    a = build_workload("random", np.random.default_rng(5), num_qubits=5, num_gates=30)
    b = build_workload("random", np.random.default_rng(5), num_qubits=5, num_gates=30)
    assert a == b


def test_load_circuit_files(tmp_path):
    qc = load_circuit_file(ROOT / "examples" / "basic.py")
    assert qc.num_qubits == 8
    ops = load_circuit_file(ROOT / "examples" / "explicit_operations.py")
    assert isinstance(ops, list)
    q = tmp_path / "c.qasm"
    q.write_text('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\ncreg c[2];\nh q[0];\ncx q[0],q[1];\n'
                 'measure q -> c;\n')
    assert load_circuit_file(q).num_qubits == 2


def test_experiment_creates_single_directory_with_reproducible_results(tmp_path):
    cfg = _exp(tmp_path)
    out = ExperimentRunner(cfg).run(progress=False)
    assert [p.name for p in (tmp_path / "results").iterdir()] == [out.name]
    for f in ("experiment.yaml", "seeds.json", "runs.csv", "summary.csv", "paired_vs_static.csv",
              "experiment_log.jsonl", "README.txt"):
        assert (out / f).exists(), f
    runs = pd.read_csv(out / "runs.csv")
    assert len(runs) == 2 * 2 * 2 and set(runs["status"]) == {"ok"}
    assert (runs["capacity_violations"] == 0).all()
    seeds = json.loads((out / "seeds.json").read_text())
    assert seeds["master_seed"] == 9 and len(seeds["run_seeds"]) == 2
    assert (out / "traces" / "point00" / "run000" / "scqr_result.json").exists()
    # same master seed -> identical metrics
    out2 = ExperimentRunner(_exp(tmp_path)).run(output_dir=tmp_path / "again", progress=False)
    runs2 = pd.read_csv(out2 / "runs.csv")
    cols = [c for c in runs.columns if not c.startswith("time_")]
    pd.testing.assert_frame_equal(runs[cols], runs2[cols])
    summary = pd.read_csv(out / "summary.csv")
    assert {"makespan_mean", "makespan_ci95", "n"} <= set(summary.columns)


def test_experiment_config_validation(tmp_path):
    with pytest.raises(ConfigurationError):
        _exp(tmp_path, methods=["magic"])
    with pytest.raises(ConfigurationError):
        _exp(tmp_path, sweep={"not.a.path": [1]})
    cfg = ExperimentConfig.from_yaml(ROOT / "experiments" / "pairs50_runs50.yaml")
    assert cfg.runs == 50 and cfg.workload["params"]["num_pairs"] == 50
    assert ExperimentConfig.from_yaml(ROOT / "experiments" / "sweep_qpus_capacity.yaml").points()


def test_cli_commands(tmp_path, capsys):
    assert main(["--log-level", "ERROR", "workloads"]) == 0
    assert "communication_pairs" in capsys.readouterr().out
    assert main(["--log-level", "ERROR", "inspect", "--circuit", str(ROOT / "examples/basic.py"),
                 "--config", str(ROOT / "configs/default.yaml")]) == 0
    assert "Communication graph" in capsys.readouterr().out
    assert main(["--log-level", "ERROR", "topology", "--file", str(ROOT / "configs/topology.yaml"),
                 "--export", str(tmp_path / "t.yaml")]) == 0
    assert (tmp_path / "t.yaml").exists()
    out = tmp_path / "run"
    assert main(["--log-level", "ERROR", "run", "--circuit", str(ROOT / "examples/acceptance.py"), "--config",
                 str(ROOT / "configs/acceptance.yaml"), "--mode", "routing_plus_schedule", "--policy", "all",
                 "--output", str(out), "--explain", "--figures"]) == 0
    text = capsys.readouterr().out
    assert "policy=static" in text and "policy=scqr" in text and "selectively rerouted" in text
    assert (out / "scqr_result.json").exists() and (out / "figures" / "scqr" / "timeline.png").exists()
    assert json.loads((out / "seed.json").read_text())["master_seed"] == 44
    assert main(["--log-level", "ERROR", "demo", "deferral", "--mode", "routing_plus_schedule"]) == 0
    assert "deferred" in capsys.readouterr().out.lower()
    assert main(["--log-level", "ERROR", "run", "--circuit", str(ROOT / "examples/basic.py"),
                 "--set", "nope.x=1"]) == 2


def test_cli_help():
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0


def test_stream_and_runtime_experiments(tmp_path):
    cfg = ExperimentConfig.from_yaml(ROOT / "experiments" / "stream_jobs.yaml")
    cfg.runs = 1
    out = ExperimentRunner(cfg).run(output_dir=tmp_path / "stream", progress=False)
    runs = pd.read_csv(out / "runs.csv")
    assert set(runs["status"]) == {"ok"} and {"throughput", "mean_turnaround"} <= set(runs.columns)
    assert len(runs) == 2 * 3   # two arrival rates x three methods
    cfg = ExperimentConfig.from_yaml(ROOT / "experiments" / "runtime_failures.yaml")
    cfg.runs = 1
    out = ExperimentRunner(cfg).run(output_dir=tmp_path / "runtime", progress=False)
    runs = pd.read_csv(out / "runs.csv")
    assert set(runs["status"]) == {"ok"} and (runs["rt_occupancy_violations"] == 0).all()
    assert (runs["rt_unfinished_operations"] == 0).all()


def test_relative_paths_resolve_from_any_directory(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)   # not the project directory
    assert main(["--log-level", "ERROR", "run", "--circuit", "examples/bell.py", "--config", "configs/default.yaml",
                 "--mode", "routing_plus_schedule"]) == 0
    assert "policy=" in capsys.readouterr().out
    assert main(["--log-level", "ERROR", "run", "--circuit", "examples/missing.py"]) == 2
    assert "looked in" in capsys.readouterr().err

# SCQR — Selective Congestion-Triggered Qubit Rerouting

A research framework for running quantum circuits on simulated **distributed
QPUs**. SCQR takes real Qiskit circuits, keeps every operation, partitions and
maps logical qubits onto QPUs, and schedules remote two-qubit gates against
time-indexed network resources (link EPR-generation slots, communication
qubits). When projected utilization reaches a trigger, it **selectively
reroutes only the affected operations**. It never commits a capacity
violation: an operation with no feasible alternative is deferred.

The finished execution plan is then:

* compiled into an **executable distributed Qiskit circuit** (gate
  teleportation, entanglement swapping, classical feed-forward), which is
  checked against the original with Qiskit Aer;
* **replayed on a discrete-event quantum-network simulator**. The tested
  default is SeQUeNCe (open source); NetSquid is an optional, currently
  unverified, backend.

Detailed docs: [ARCHITECTURE](docs/ARCHITECTURE.md) · [ALGORITHM](docs/ALGORITHM.md) ·
[CONFIGURATION](docs/CONFIGURATION.md) · [EXPERIMENTS](docs/EXPERIMENTS.md)

## Installation

Requires Python 3.10–3.12. Python 3.12 is the tested version; NetSquid's own
wheels are only published for older Python versions.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
```

Dependencies (installed automatically): `qiskit`, `qiskit-aer`, `networkx`,
`numpy`, `pandas`, `matplotlib`, `pyyaml`, `sequence` (SeQUeNCe).

**Optional NetSquid backend.** NetSquid needs a free account from
https://netsquid.org:

```bash
pip install --extra-index-url https://<user>:<password>@pypi.netsquid.org netsquid
pytest tests/test_network_simulation.py -m netsquid     # verifies the NetSquid kernel
```

## Basic example

```python
from qiskit import QuantumCircuit
from scqr import SCQREngine

qc = QuantumCircuit(8)
qc.h(0); qc.h(1)
qc.cx(0, 5); qc.ry(0.4, 5); qc.cx(5, 7); qc.cx(2, 6)
qc.measure_all()

engine = SCQREngine.from_config("configs/default.yaml")
result = engine.run(qc)

print(result.summary())      # key metrics
print(result.explain())      # every congestion / rerouting / deferral decision, in words
result.save("results/my_run")  # JSON + CSV + OpenQASM 3 of the routed circuit
```

With the default 4 QPUs × 4 qubits, the communication-aware partitioner
colocates every interacting pair of this circuit, so there are no remote
operations. Tighten the hardware to see distribution:
`engine = SCQREngine.from_config("configs/default.yaml", overrides={"qpus.qubits_per_qpu": 2})`.

Explicit operation lists are accepted too:

```python
result = engine.run([{"gate": "h", "qubits": [0]}, ("cx", [0, 5]),
                     {"gate": "ry", "qubits": [5], "params": [0.4]},
                     {"gate": "measure", "qubits": [5], "clbits": [0]}])
```

Compare the three methods on identical inputs (same circuit, topology, initial
mapping, seed and resources):

```python
results = engine.compare(qc)          # {"static": ..., "global": ..., "scqr": ...}
```

Main result fields: `operations`, `operation_dag`,
`logical_communication_graph`, `topology`, `initial_partition`,
`initial_mapping`, `execution_windows`, `scheduled_operations`, `routes`,
`resource_reservations`, `congestion_events`, `rerouting_events` (plus
`rerouting_decisions`, which includes rejected candidates),
`deferred_operations`, `repartition_events`, `final_mapping`,
`final_execution_plan`, `routed_circuit`, `network_statistics`,
`quantum_results`, `metrics`.

## CLI

```bash
python -m scqr --help
python -m scqr run --circuit examples/basic.py
python -m scqr run --circuit examples/basic.py --config configs/default.yaml
python -m scqr run --circuit examples/acceptance.py --config configs/acceptance.yaml --policy all --explain
python -m scqr run --circuit my.qasm --mode routing_plus_schedule --set qpus.count=6 --output results/x --figures
python -m scqr inspect --circuit examples/basic.py
python -m scqr topology --config configs/default.yaml
python -m scqr topology --file configs/topology.yaml
python -m scqr demo congestion          # SCQR trigger -> selective reroute
python -m scqr demo deferral            # no feasible route -> deferral
python -m scqr experiment --config experiments/pairs50_runs50.yaml
python -m scqr workloads
```

Circuit files are `.py` files (defining `build_circuit()` or a module-level
`circuit`, which may also be an operation list) or `.qasm` files (OpenQASM 2 or 3).

## Configuration

YAML, validated; unknown keys are rejected. See `configs/default.yaml` and
[CONFIGURATION.md](docs/CONFIGURATION.md). Key choices:

* `scqr.enabled: false` gives Baseline A (static shortest path),
  `scqr.selective: false` gives Baseline B (global rerouting), and the default
  is SCQR.
* `scqr.repartitioning: true` enables selective repartitioning.
* `simulation.mode` is one of `routing_only`, `routing_plus_schedule`,
  `network_simulation`, `qiskit_simulation`, `full`. `netsquid` is
  `network_simulation` forced onto NetSquid.
* `network_simulation.backend` is one of `auto`, `sequence`, `netsquid`.
* `simulation.seed` is the master seed for every random stream.

## Tests

```bash
pytest                      # 78 passed, 1 skipped (the NetSquid-only test) in about 20 s
```

## Experiments

```bash
python -m scqr experiment --config experiments/pairs50_runs50.yaml         # 50 pairs x 50 runs x 3 methods (~5 s)
python -m scqr experiment --config experiments/sweep_qpus_capacity.yaml   # sweep: QPU count x link capacity x pairs
```

Each invocation creates one directory `results/<name>_<timestamp>/` containing
the resolved config, all seeds, `runs.csv`, `summary.csv` (mean, std, 95% CI),
`paired_vs_static.csv`, optional traces and figures, and the structured
decision log. See [EXPERIMENTS.md](docs/EXPERIMENTS.md).

## What is simulated vs. hardware-realistic

| Aspect | Status |
|---|---|
| Gate-level computation | Exact. The routed distributed circuit is simulated with Aer and compared with the original. |
| Remote gates | Gate teleportation (CX/CZ/ECR), state teleportation (SWAP, qubit moves), entanglement swapping, with real classical feed-forward in the routed circuit. |
| EPR generation | **Abstracted**: deterministic duration `epr_generation + latency`. No probabilistic heralding, photon loss or retries. Links are bidirectional channels with an integer number of concurrent generation slots. |
| EPR quality | Werner source fidelity, depolarizing channel, swapping composition. Simulated as density matrices in SeQUeNCe and matched to the analytic model. Optional memory decoherence. |
| Timing | Configurable abstract durations (1 unit = 1 ns in the simulators). Not calibrated to a specific device. |
| Intra-QPU connectivity | All-to-all within a QPU. No intra-QPU routing. |
| Control plane | Swap outcomes and teleportation corrections are explicit classical messages. The "end-to-end pair ready" notification is not separately delayed. |

## Known limitations

* NetSquid backend not verified (it could not be installed during
  development); SeQUeNCe is the tested backend.
* Classically controlled circuits (`if_test`, mid-circuit feed-forward in the
  *input*) are rejected. Use deferred measurement.
* Rerouting only acts on operations pending in the current scheduling window.
  Committed reservations are never moved.
* SCQR cannot help when every alternative path is equally congested
  (tree-like or uniformly saturated networks), or when the bottleneck is an
  endpoint's communication qubits. Selective repartitioning targets the latter.
* Remote SWAP needs two concurrent EPR pairs, so it can never be placed on
  capacity-1 links (a clear `SchedulingError` is raised).
* State-vector validation is limited by `validation.max_qubits` (the MPS
  simulator handles ~20–30 routed qubits comfortably).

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

Everything can also run **dynamically**:

* **Dynamic circuits.** Mid-circuit measurement and classical feed-forward
  (`if_test`/`if_else`, `switch`, bounded `for` loops) are supported.
* **Dynamic networks.** Link outages, capacity and latency changes, and random
  failures can happen over time, and jobs can arrive as a stream.
* **Runtime rerouting.** In the discrete-event simulation, entanglement is
  stochastic and links can fail, and SCQR reroutes while the program runs.
* **Interactive dashboard.** `python -m scqr serve` opens a local web app for
  running and exploring all of the above.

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

## Many circuits

SCQR accepts arbitrary circuits: QASM 2/3 files, `.py` files, folders, globs and
Python objects. A `.py` file can define one circuit (`build_circuit()` or
`circuit`) or several (`build_circuits()` or `circuits`, as a list or a
`{name: circuit}` dict).

**Each circuit on its own system** (same configuration and seed for all):

```bash
python -m scqr run --circuit examples/circuits examples/multi_circuits.py "my_circuits/*.qasm" --policy all
```
```python
from scqr.experiments.workloads import load_circuits
batch = engine.compare_many(load_circuits(["examples/circuits", "my_circuits/"]))
print(batch.summary())
batch.table()             # one row per (circuit, policy)
batch.save("results/batch")
```

* New circuits can be generated into `my_circuits/`:
  * `python -m scqr generate --workload random --count 5` uses a ready-made
    family;
  * `python -m scqr generate-custom --pattern clustered --qubits 12
    --two-qubit-gates 40` chooses the properties: pattern, size, concurrency,
    gate mix and feed-forward.

  See `docs/HOW_TO_RUN_CIRCUITS.md`.
* A failing circuit is reported with its error, and the others still run.
* Generated topologies grow to fit wide circuits (`qpus.auto_scale`).
* Driver scripts found while scanning folders are skipped. Broken circuit
  files are reported, never silently skipped.

**All circuits concurrently on one shared system** (as jobs, with optional
arrival times):

```bash
python -m scqr run --circuit examples/circuits --together --arrival-gap 50 --policy all
```
```python
engine.run_together(circuits, arrivals=[0, 50, 100], policies=["static", "scqr"])
```

The same works in experiments (`workload: {files: [...], together: false}`)
and in the dashboard's *Multiple circuits* source.

**Validation at any size.** Small routed circuits are simulated in full and
compared with the original. Wider ones, or simulations that exceed
`validation.timeout_s`, use **compositional validation**: every distributed
gadget used (remote CX/CZ/ECR/SWAP/MOVE at each route length) is checked
exactly against its ideal gate, and the plan is checked to run every operation
once, in dependency order, on the correctly mapped qubits. Reports state which
`level` was used.

## Dynamic capabilities

### Dynamic circuits (classical feed-forward)

```python
from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
q, m = QuantumRegister(3), ClassicalRegister(2, "m")
qc = QuantumCircuit(q, m)
qc.h(1); qc.cx(1, 2); qc.cx(0, 1); qc.h(0)
qc.measure(0, m[0]); qc.measure(1, m[1])
with qc.if_test((m[1], 1)):
    qc.x(2)                       # executed on another QPU after the bit arrives
with qc.if_test((m[0], 1)):
    qc.z(2)
result = engine.run(qc)
```

Control flow is flattened into **conditional operations**. Each one carries its
condition (`if[c1] X(q2)`, `if[(c0 ^ c1)] X(q4)`, switch cases, else
branches), and its classical dependencies are added to the DAG. The planner
waits for the measured bits to cross the classical network (shortest-latency
path). Conditional operations, including whole remote-gate protocols, are
emitted inside `if_test` in the routed circuit and validated in Aer.
`while_loop`/`break`/`continue` are rejected because their iteration count
depends on the data.

### Dynamic networks and streaming jobs

```yaml
dynamics:
  events:                                  # announced: known to the planner
    - {time: 100, link: [0, 2], type: down}
    - {time: 400, link: [0, 2], type: up}
    - {time: 80,  link: [1, 2], type: latency, value: 20}
  random_failures: {rate: 0.002, mean_downtime: 150}   # unannounced: realised at runtime only
```

* **Planning.** The planner sees an outage as zero capacity, so SCQR routes
  around it while static routing waits.
* **Latency changes.** Remote operations are timed with the worst latency in
  force during their execution.
* **Streams.** `engine.generate_jobs(...)` and `engine.compare_stream(jobs)`
  admit Poisson-arriving jobs onto free qubits. Jobs share one capacity ledger,
  and the run reports throughput, admission wait and turnaround.

### Runtime rerouting (`simulation.mode: runtime_simulation`)

The plan is **executed** in the discrete-event simulator rather than replayed:

* **Stochastic entanglement.** EPR generation is stochastic
  (`runtime.epr_success_probability`).
* **Link events at run time.** Link failures and recoveries happen during the
  simulation.
* **Admission control.** Every operation must acquire live capacity before it
  starts, so capacity is never exceeded.
* **Runtime policy.**
  * *static* waits;
  * *SCQR* reroutes only an operation whose route is blocked, and aborts and
    reroutes in-flight operations that lose a link;
  * *global* re-evaluates every waiting operation.

Each runtime decision is explained.

### Interactive dashboard

```bash
python -m scqr serve            # http://127.0.0.1:8765  (add --open to launch a browser)
```

**Inputs:** pick a demo, a workload generator, an example, pasted OpenQASM or
a job stream. Edit the hardware, network, congestion, dynamics and runtime
settings, then choose policies and a mode.

**Tabs:**
* *Overview*: metric comparison.
* *Topology*: congested links, and the initial vs reserved route per operation.
* *Timeline*: Gantt chart of the plan or the runtime execution.
* *Utilization*: per-resource timelines with threshold and capacity.
* *Decisions*: explanations of every congestion, reroute and deferral.
* *Simulation*: replay and runtime statistics.
* *Jobs*: stream jobs.

The server only binds to localhost by default and uses no extra dependencies.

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
python -m scqr run --circuit examples/circuits examples/multi_circuits.py --policy all    # many circuits
python -m scqr run --circuit "examples/circuits/*.qasm" --together --arrival-gap 50      # shared system
python -m scqr run --circuit examples/dynamic_circuit.py --mode full
python -m scqr run --circuit examples/basic.py --mode runtime_simulation --set runtime.epr_success_probability=0.3
python -m scqr experiment --config experiments/pairs50_runs50.yaml
python -m scqr workloads                                                 # generator families + parameters
python -m scqr generate --workload qaoa --param num_qubits=12 --count 3   # new circuits from a family
python -m scqr generate-custom --pattern hub --qubits 12 --two-qubit-gates 40   # circuits with chosen properties
python -m scqr serve
```

`--circuit` accepts one or more files, folders (`--recursive` for subfolders)
and glob patterns.
* `.py` files define `build_circuit()`/`circuit` or `build_circuits()`/`circuits`.
  A circuit may also be an operation list.
* `.qasm` files can be OpenQASM 2 or 3.

Relative paths are resolved against the current directory, then the project
directory.

## Configuration

YAML, validated; unknown keys are rejected. See `configs/default.yaml` and
[CONFIGURATION.md](docs/CONFIGURATION.md). Key choices:

* `scqr.enabled: false` gives Baseline A (static shortest path),
  `scqr.selective: false` gives Baseline B (global rerouting), and the default
  is SCQR.
* `scqr.repartitioning: true` enables selective repartitioning.
* `simulation.mode` is one of `routing_only`, `routing_plus_schedule`,
  `network_simulation`, `qiskit_simulation`, `runtime_simulation`, `full`.
  `netsquid` is `network_simulation` forced onto NetSquid.
* `dynamics.*` sets link events and random failures; `runtime.*` sets
  stochastic entanglement and the runtime policy.
* `network_simulation.backend` is one of `auto`, `sequence`, `netsquid`.
* `simulation.seed` is the master seed for every random stream.

## Tests

```bash
pytest                      # 120 passed, 1 skipped (the NetSquid-only test) in about 30 s
```

## Experiments

```bash
python -m scqr experiment --config experiments/pairs50_runs50.yaml         # 50 pairs x 50 runs x 3 methods (~5 s)
python -m scqr experiment --config experiments/sweep_qpus_capacity.yaml   # sweep: QPU count x link capacity x pairs
python -m scqr experiment --config experiments/runtime_failures.yaml      # stochastic EPR + random link failures
python -m scqr experiment --config experiments/stream_jobs.yaml           # Poisson job stream + maintenance outage
python -m scqr experiment --config experiments/my_circuits.yaml           # your own circuit files, per-circuit results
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
| EPR generation | Planning and replay: deterministic duration `epr_generation + latency`. Runtime simulation: repeated attempts of `epr_generation·p`, each succeeding with probability `p` (same mean). Photon loss is not modelled separately from `p`. Links are bidirectional channels with an integer number of concurrent generation slots. |
| Network dynamics | Link outages, capacity and latency changes, and Poisson random failures. Announced events are known to the planner; random failures only occur at runtime. Classical messages are not capacity-limited. |
| EPR quality | Werner source fidelity, depolarizing channel, swapping composition. Simulated as density matrices in SeQUeNCe and matched to the analytic model. Optional memory decoherence. |
| Timing | Configurable abstract durations (1 unit = 1 ns in the simulators). Not calibrated to a specific device. |
| Intra-QPU connectivity | All-to-all within a QPU. No intra-QPU routing. |
| Control plane | Swap outcomes and teleportation corrections are explicit classical messages. The "end-to-end pair ready" notification is not separately delayed. |

## Known limitations

* NetSquid backend not verified (it could not be installed during
  development); SeQUeNCe is the tested backend.
* Dynamic circuits:
  * `while_loop`/`break`/`continue` and standalone classical variables are
    rejected, as are blocks that write their own condition bits.
  * Conditional operations are planned (and replayed) as if they execute,
    which reserves resources for the worst case.
  * The network simulators do not simulate data qubits, so they cannot
    evaluate conditions; correctness is validated in Qiskit Aer.
* The runtime policy does not estimate how long a blocked route will stay
  blocked. When a feasible detour exists it takes it rather than waiting.
* Streaming jobs: selective repartitioning is disabled, and the runtime mode is
  not available for streams.
* Rerouting only acts on operations pending in the current scheduling window.
  Committed reservations are never moved.
* SCQR cannot help when every alternative path is equally congested
  (tree-like or uniformly saturated networks), or when the bottleneck is an
  endpoint's communication qubits. Selective repartitioning targets the latter.
* Remote SWAP needs two concurrent EPR pairs, so it can never be placed on
  capacity-1 links (a clear `SchedulingError` is raised).
* Validation of wide routed circuits is compositional (verified gadgets plus
  plan structure), not a full-circuit simulation. The report's `level` says
  which was used.

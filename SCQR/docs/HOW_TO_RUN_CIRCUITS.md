# Running SCQR on different circuits

This guide covers running SCQR on your own circuits, on many circuits at once,
and on freshly generated random circuits, and how to explain what it does.

---

## Step 1. Open the project

```bash
cd /home/pdave9876/DQCode
source .venv/bin/activate
cd SCQR
pytest            # optional sanity check: 120 passed, 1 skipped
```

## Step 2. Put your circuits in files

A folder such as `my_circuits/` can hold any mix of the three formats below.

**OpenQASM 2 or 3** (`.qasm`):

```
OPENQASM 2.0;
include "qelib1.inc";
qreg q[6];
creg c[6];
h q[0];
cx q[0],q[3];
cx q[1],q[4];
measure q -> c;
```

**Python, one circuit** (`.py` with a `build_circuit()` function):

```python
from qiskit import QuantumCircuit

def build_circuit():
    qc = QuantumCircuit(6)
    qc.h(0)
    qc.cx(0, 3)
    qc.measure_all()
    return qc
```

**Python, several circuits in one file** (`build_circuits()` returning a dict or list):

```python
from qiskit import QuantumCircuit

def build_circuits():
    a = QuantumCircuit(4); a.h(0); a.cx(0, 3); a.measure_all()
    b = QuantumCircuit(6); b.h(0); b.cx(0, 5); b.cx(1, 4); b.measure_all()
    return {"small": a, "wide": b}
```

**Or generate new circuits** instead of writing them by hand. Both commands
save loadable files (`.qasm`, or `.qpy` when OpenQASM cannot express the
circuit).

*From a ready-made family* (list the families and their parameters with
`python -m scqr workloads`):

```bash
python -m scqr generate --workload random --param num_qubits=10 --param num_gates=80 --count 5 --seed 1
python -m scqr generate --workload qaoa --param num_qubits=12 --param layers=2
```

*With chosen properties*:

```bash
python -m scqr generate-custom --qubits 12 --two-qubit-gates 40 --pattern clustered --cross-fraction 0.3
python -m scqr generate-custom --pattern hub --hubs 2 --gates cx,cz,swap --conditional-fraction 0.2 --count 3
```

| Option | Effect |
|---|---|
| `--qubits`, `--two-qubit-gates`, `--single-qubit-density` | size and gate density |
| `--pattern random` | uniformly random qubit pairs |
| `--pattern nearest` | neighbouring pairs on a ring (little network traffic) |
| `--pattern all_to_all` | cycles through every pair |
| `--pattern clustered` (with `--clusters`, `--cross-fraction`) | groups that mostly interact internally |
| `--pattern hub` (with `--hubs`) | hot-spot qubits in every gate |
| `--pattern bipartite` | two halves that only interact with each other (most network traffic) |
| `--sequential` | one two-qubit gate per layer (low concurrency); default is packed parallel layers |
| `--gates` | two-qubit gate types: any of `cx,cz,swap,ecr` |
| `--conditional-fraction` | share of gates preceded by a mid-circuit measurement and a conditional X (dynamic circuit) |
| `--count`, `--seed` | how many circuits; the same seed gives the same circuits, a new seed new ones |
| `--out`, `--name` | output folder (default `my_circuits/`) and file-name prefix |

Supported: the standard gate set (any other gate is decomposed automatically),
measurement, reset, barrier, `if_test` / `else`, `switch` and fixed `for` loops.
Ready-made examples live in `examples/circuits/` and `examples/multi_circuits.py`.

## Step 3. Run one circuit

```bash
python -m scqr run --circuit my_circuits/ghz.qasm --policy all --explain
```

* `--policy all` runs static, global and SCQR on identical inputs and shows
  them side by side.
* `--explain` prints every congestion event and rerouting decision in plain
  words.

## Step 4. Run many circuits at once

```bash
python -m scqr run --circuit my_circuits/ --policy all --output results/my_batch
```

* `--circuit` takes any number of files, folders and patterns
  (`"my_circuits/*.qasm"`); add `--recursive` to include subfolders.
* You get one summary table: one row per circuit and method.
* Each circuit runs on its own fresh system with the same settings.
* A broken circuit is reported, and the others still run.
* `results/my_batch/batch_summary.csv` holds the table; one subfolder per
  circuit holds the details.

## Step 5. (Optional) Run them together on one shared system

```bash
python -m scqr run --circuit my_circuits/ --together --arrival-gap 50 --policy all
```

* The circuits arrive 50 time units apart.
* Each one waits for free qubits.
* They all compete for the same network links.

## Step 6. Choose the hardware (optional)

Add `--set` overrides to any command:

```bash
python -m scqr run --circuit my_circuits/ --policy all \
    --set qpus.count=6 --set qpus.qubits_per_qpu=3 \
    --set 'network.link_capacity={"min":1,"max":3}' --set network.density=0.6
```

Scarce link capacity and a network with alternative paths are where
congestion, and therefore SCQR, matter. If a circuit is wider than the
hardware, QPUs are added automatically.

## Step 7. Produce proper results (experiments)

**A. Your own circuits, tested on many random networks.**

Copy `experiments/my_circuits.yaml` and change the file list (paths are
relative to the YAML file):

```yaml
  workload:
    files: [../my_circuits]
```

```bash
python -m scqr experiment --config experiments/my_circuits.yaml
```

The circuits stay the same in every run; the network changes from run to run.

**B. A different random circuit in every run.**

Use a generator instead of files (see `experiments/pairs50_runs50.yaml`):

```yaml
  workload:
    name: communication_pairs        # or: random, qaoa, qft, ghz, variational, ...
    params: {num_qubits: 20, num_pairs: 50}
  runs: 50                           # 50 different circuits
```

```bash
python -m scqr experiment --config experiments/pairs50_runs50.yaml
python -m scqr workloads             # lists all generators
```

Every run has its own seed, and all seeds come from `master_seed`, so the
whole experiment can be reproduced exactly. Change `master_seed` to get a
fresh set of circuits.

## Step 8. Read the results

Each experiment writes one folder: `results/<name>_<date-time>/`.

| File | What it contains |
|---|---|
| `summary.csv` | mean, standard deviation and 95% CI per method (and per circuit) |
| `paired_vs_static.csv` | SCQR and global minus static on the same inputs (the main evidence) |
| `runs.csv` | every single run |
| `seeds.json`, `experiment.yaml` | everything needed to reproduce the run |

Columns that matter for SCQR:

| Column | Meaning |
|---|---|
| `reconsidered_operations` | how selective each method is; lower = more selective |
| `total_defer_time` | time lost waiting for congested links |
| `rerouted_operations` | how many operations changed route |
| `makespan` | total completion time |
| `capacity_violations` | must always be 0 |

**Figures.** Add `--figures` to `run` (or set `save_figures: true` in an
experiment) to get, per method, in `figures/<method>/`:

| Figure | What it shows |
|---|---|
| `congestion_events.png` | one network snapshot per congestion event: the triggering link with its projected utilization (before the method acted) and committed utilization, the affected vs untouched remote operations of that window, and the old (dashed) and new (blue band) route of each reroute. **This is the figure for the "selective" claim.** |
| `topology.png` | every link labelled normal / congested / saturated by its peak committed utilization; dashed = congestion detected while planning |
| `utilization.png` | committed utilization over time per link and communication-qubit pool; red markers = projected utilization at each congestion event |
| `routes.png` | old vs new route of each rerouted operation |
| `timeline.png` | Gantt chart; rerouted operations outlined, deferred ones hatched |
| `communication_graph.png` | which logical qubits interact, coloured by QPU |

Compare `static/congestion_events.png` with `scqr/congestion_events.png`:
same events, but SCQR's committed utilization on the trigger link is lower
where it rerouted, while static routing defers instead.

## Step 9. Explore visually (optional)

```bash
python -m scqr serve --open
```

Pick **Multiple circuits**, tick your files (or paste OpenQASM), choose the
policies and press **Run**.

---

# How to explain SCQR to others

**The problem (one sentence).** A quantum program that is too big for one
quantum computer is split across several, and every two-qubit gate between
machines needs entanglement sent over network links. Those links have limited
capacity, so they get congested.

**What SCQR does (three steps).**
1. It plans every operation over time and checks how much of each link and
   communication qubit is in use: *utilization = demand / capacity*.
2. When a resource crosses a threshold (60%), it finds only the operations
   using that resource.
3. For those operations alone, it tries alternative paths and switches one
   if that is clearly better. Everything else stays untouched.

**What it never does.** It never overloads a link. If no path fits, the
operation waits.

**How we test it.** Every circuit is run three ways on identical inputs:
* static: always the shortest path;
* global: re-plan everything when there is congestion;
* SCQR: re-plan only what is affected.

We repeat this over many runs, with different random circuits or networks,
and compare the paired results.

**What the results say.**
* SCQR significantly reduces the time lost to congestion compared with static
  routing.
* It matches global re-planning while reconsidering about 37% fewer
  operations.
* Total completion time did not differ significantly in our benchmark, which
  we report honestly.

**How we know the answers are right.**
* Small distributed programs are simulated in full and compared with the
  original circuit.
* For large ones, every building block is verified exactly, and the plan is
  checked to run every operation once, in order, on the right qubits.
* A separate network simulator (SeQUeNCe) replays the plan with real timing
  and entanglement.

**One-line summary.** *"SCQR watches the network while planning, and when a
link gets congested it reroutes only the operations that use that link,
never exceeding capacity."*

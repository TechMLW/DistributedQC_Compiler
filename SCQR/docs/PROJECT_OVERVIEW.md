# SCQR — Project overview

**Selective Congestion-Triggered Qubit Routing (SCQR)** for distributed quantum
computing: what was built, how every part works, what was measured, and where
the limits are.

---

## 1. The research problem

A quantum program that is too large for one quantum processor (QPU) can be
split across several QPUs connected by a quantum network. A two-qubit gate
between qubits on different QPUs then needs **entanglement** (EPR pairs)
distributed over network links, after which the gate is carried out by
**gate teleportation**.

Network links and the QPUs' communication qubits are **scarce resources**:
* a link can generate only a few EPR pairs at a time;
* a QPU has only a few communication qubits.

When many remote gates want the same link at the same time, the link becomes
**congested** and gates have to wait.

**Research question.** Can a router that *detects congestion from actual
resource demand* and then *reroutes only the operations that use the
congested resource* reduce congestion delay, compared with
1. always using the shortest path (static routing), and
2. re-planning every operation whenever congestion appears (global rerouting)?

And can it do so without ever exceeding resource capacity?

---

## 2. What was built (summary)

A complete research framework in Python (package `scqr`, about 12,000 lines
including tests). It:

1. **Accepts real quantum circuits.** Qiskit circuits, OpenQASM 2/3 files,
   Python files and operation lists, one or many at a time, including dynamic
   circuits with measurement feed-forward.
2. **Models a distributed quantum computer:** QPUs, physical qubits,
   communication qubits, network links with capacity, latency and fidelity,
   and optionally links that change or fail over time.
3. **Places the qubits on QPUs** and **plans every operation in time**, with
   explicit reservations of network resources.
4. **Detects congestion** and applies **SCQR selective rerouting**, with two
   baselines (static, global) for comparison.
5. **Never commits a capacity violation.** If nothing fits, the operation
   waits.
6. **Checks that the distributed program computes the same thing** as the
   original circuit (Qiskit Aer).
7. **Re-executes the plan in a quantum-network simulator** (SeQUeNCe) with
   real timing and entanglement states. A run-time mode executes it with
   random entanglement failures and link failures, rerouting online.
8. **Runs reproducible experiments** (many seeds and parameter sweeps) and
   reports statistics.
9. **Provides a command-line tool, an interactive web dashboard, figures and
   documentation, and 120 automated tests.**

---

## 3. The pipeline, step by step

```
 circuit(s) ─► 1 Parse ─► 2 DAG ─► 3 Communication graph ─► 4 Hardware model
           ─► 5 Partition & map ─► 6 Candidate routes ─► 7 Resource demand
           ─► 8 Planner (reservations, congestion detection, SCQR, deferral)
           ─► 9 Execution plan ─► 10 Routed circuit + validation
           ─► 11 Network simulation (replay or run-time) ─► 12 Metrics & results
```

Each step below lists what it does, why it is needed, and where the code is
(paths are relative to `src/scqr/`).

### Step 1 — Parse the circuit
**Code:** `circuit/parser.py`, `circuit/operations.py`

* **What it does.** Reads the circuit and turns every instruction into an
  `Operation`: id, gate, logical qubits, parameters, classical bits.
  * Gates outside the supported set (e.g. Toffoli, QFT) are decomposed *one
    instruction at a time*, so the order and origin of every operation are
    preserved.
  * Dynamic circuits (`if_test`/`else`, `switch`, fixed `for` loops) are
    flattened into *conditional operations*, each carrying its classical
    condition.
* **Why.** The circuit is the workload. Every operation must stay
  identifiable: two `CX(q0,q5)` gates are two operations, never merged.

### Step 2 — Operation dependency graph (DAG)
**Code:** `circuit/dag.py`

* **What it does.** Records which operation must finish before which:
  * operations on the same qubit;
  * operations on the same classical bit;
  * barriers;
  * measurement → conditional operation.

  It also computes layers (sets of operations that could run in parallel) and
  each operation's *criticality*: the length of the longest remaining path to
  the end of the circuit.
* **Why.** Scheduling must respect the program's real dependencies, and it
  must not assume all operations happen at once.

### Step 3 — Logical communication graph
**Code:** `circuit/comm_graph.py`

* **What it does.** Builds a graph whose nodes are qubits; an edge counts how
  often two qubits interact.
* **Why.** It is used only to decide which qubits to keep together on one QPU.
  It is an analysis tool and never replaces the DAG.

### Step 4 — Hardware and network model
**Code:** `hardware/topology.py`, `hardware/builders.py`, `hardware/dynamics.py`

* **What it does.**
  * **QPUs:** data qubits, communication qubits and local-gate capacity.
  * **Links:** capacity (concurrent EPR generations), latency, fidelity,
    error rate and availability.
  * **Topologies:** random (seeded), line, ring, grid, star, full, from a
    file, or explicit. Generated topologies grow automatically if a circuit is
    too wide.
  * **Optional dynamics:** links going down or up, or changing capacity or
    latency over time, plus random failures.
* **Why.** Congestion only exists relative to finite resources. A link is
  treated as a *resource*, never as an operation.

### Step 5 — Partitioning and mapping
**Code:** `mapping/partition.py`, `mapping/mapping.py`

* **What it does.**
  * **Partitioning** assigns logical qubits to QPUs within their capacity.
    The default *communication-aware* partitioner keeps strongly interacting
    qubits together, minimising interaction count × hop distance. Simpler
    baselines (sequential, round-robin, random, explicit) are available.
  * **Mapping** keeps the explicit chain *logical qubit → physical qubit →
    QPU*.
* **Why.** A gate is *remote* (needs the network) exactly when its two qubits
  sit on different QPUs.

### Step 6 — Candidate routes
**Code:** `routing/routes.py`

* **What it does.** For a pair of QPUs it produces possible paths: the
  shortest by hops, by latency or by fidelity; the K-shortest; and paths that
  avoid a given link. Each route knows its total latency and its estimated
  end-to-end entanglement fidelity. Candidate sets are cached.
* **Why.** Rerouting needs alternatives. A route is only a *proposal*; it
  consumes nothing until it is reserved.

### Step 7 — Resource demand (the timing model)
**Code:** `resources/demand.py`, `resources/durations.py`

* **What it does.** For a remote gate on a route, it computes:
  * **duration** = entanglement generation on every hop (in parallel) +
    entanglement swapping at intermediate QPUs + the teleportation protocol
    (local gates, measurements, two classical messages);
  * **resource demand:**
    * each link on the route is busy while it generates its EPR pair;
    * the communication qubits at both ends are busy for the whole operation;
    * intermediate QPUs need two communication qubits until they have swapped.
* **Why.** This defines exactly *what* congestion means: concrete demand on
  concrete resources over concrete time intervals.

### Step 8 — The planner, where SCQR runs
**Code:** `resources/ledger.py`, `scheduling/planner.py`,
`algorithm/congestion.py`, `algorithm/objective.py`, `algorithm/rerouting.py`

* **Reservation ledger.** Stores *tentative* reservations (proposals) and
  *committed* ones (the plan), and answers *utilization =
  demand / capacity* for any resource and time. It **refuses** any commit
  that would push utilization above 100%.
* **Window by window** (one DAG layer at a time):
  1. **Propose.** Every operation gets a ready time (its predecessors have
     finished; for conditional operations, the measurement result has
     arrived over the network). Remote operations tentatively take their
     shortest route.
  2. **Detect congestion.** Projected utilization is computed for every link
     and communication-qubit pool. At 60% or more, a *congestion event* is
     recorded, listing the operations that cause it.
  3. **SCQR selective rerouting.**
     * Only the operations using a congested resource are considered.
     * For each one, the alternative routes are scored with an objective that
       weighs congestion, extra latency, extra hops, fidelity loss and delay
       (including how long the current route would have to wait).
     * The single best improving change is applied, utilization is
       recomputed, and the loop repeats.
     * Every other operation is left untouched.
     * Each decision is stored with a written explanation.
  4. **Commit.** Operations are committed, most critical first. One that would
     exceed capacity is either moved to a feasible alternative or **deferred**
     to the earliest time it fits.
* **Baselines**, run on identical inputs:
  * **static:** shortest route only; it waits when the route is full;
  * **global:** on any congestion, re-plan *every* waiting remote operation.
* **Why.** This is the contribution: rerouting *triggered by measured
  congestion* and *restricted to the affected operations*, with a hard
  capacity guarantee.

### Step 9 — Execution plan
**Code:** `scheduling/plan.py`

* **What it does.** The final schedule. For every operation: start and end
  time, route, reservations, and whether it was rerouted or deferred, and why.
* **Validation.** The plan is checked for dependency order and per-qubit
  exclusivity, and the ledger is audited (no resource over 100% at any time).
  A plan that fails is rejected, never returned.

### Step 10 — Routed circuit and correctness validation
**Code:** `backends/qiskit_routed.py`, `validation/qiskit_validation.py`,
`validation/compositional.py`

* **Routed circuit.** The plan is turned into a real, runnable Qiskit
  circuit:
  * every QPU gets its own data and communication qubits;
  * remote gates become gate teleportation, with entanglement swapping on
    multi-hop routes and classical feed-forward.
* **Validation** (does the distributed program compute the same result as the
  original?):
  * **Small programs:** the whole routed circuit is simulated and its output
    distribution compared with the original.
  * **Large programs:** compositional validation.
    1. Every distributed building block that is used (remote CX, CZ, ECR,
       SWAP or MOVE at each route length) is verified exactly against the
       ideal gate.
    2. The plan is checked to run every operation once, in order, on the
       correctly mapped qubits.

    A deliberately broken building block is detected (there is a test for
    this).

### Step 11 — Network simulation
**Code:** `backends/network_sim.py`, `backends/sequence_backend.py`,
`backends/runtime.py`, `backends/netsquid_backend.py`

* **Plan replay** (`network_simulation`). The plan is executed in
  **SeQUeNCe**, an open-source discrete-event quantum-network simulator:
  * entangled pairs are real density-matrix states, sent through simulated
    quantum channels and swapped at intermediate QPUs;
  * classical messages travel over simulated channels.

  This independently confirms the plan's timing (no operation finishes later
  than planned), capacity use (no violation) and entanglement fidelity (it
  matches the analytic model).
* **Run-time execution** (`runtime_simulation`):
  * entanglement attempts fail randomly and links can fail without warning;
  * operations start only when their resources are free;
  * SCQR reroutes blocked operations, and aborts and reroutes operations that
    lose a link mid-way;
  * static routing waits.
* **NetSquid.** A kernel exists, but NetSquid requires registration that was
  not available, so it is **unverified**. SeQUeNCe is the tested backend.

### Step 12 — Metrics, experiments and results
**Code:** `metrics.py`, `result.py`, `experiments/runner.py`,
`experiments/workloads.py`

* **Metrics:**
  * operation counts (local / remote);
  * congestion events and peak / average utilization;
  * rerouted and *reconsidered* operations (the selectivity measure);
  * deferred operations and defer time;
  * makespan (total completion time);
  * route overhead and fidelity;
  * capacity violations (always 0);
  * simulation statistics and wall-clock time per stage.
* **Experiments:**
  * sweeps over any parameter;
  * many independent runs;
  * all methods on identical inputs;
  * every seed derived from one master seed and saved, so any experiment can
    be reproduced exactly.
* **Outputs:** `runs.csv`, `summary.csv` (mean and 95% CI),
  `paired_vs_static.csv` (paired per-run differences), traces and figures.

### Extra capabilities
* **Many circuits.**
  * Batch: each circuit runs on its own system, with per-circuit results and
    errors.
  * *Together:* all circuits are jobs on one shared system, waiting for free
    qubits and competing for links.
  * Job streams arrive over time (Poisson).
* **Interfaces.**
  * Command line: `python -m scqr run | experiment | demo | inspect |
    topology | workloads | serve`.
  * A local web dashboard.
  * Figures (topology, congestion-event snapshots, routes, Gantt timeline,
    utilization).
* **Repartitioning** (moving qubits between QPUs) exists as an optional,
  switched-off module. It is **outside the scope** of this study.

---

## 4. Key design decisions and problems found along the way

| Issue found | What was done |
|---|---|
| NetSquid could not be installed (registration) | Built a simulator-independent replay layer; SeQUeNCe kernel tested, NetSquid kernel kept but marked unverified |
| Early SCQR rerouted when waiting would have been faster | Objective made *wait-aware*: it compares "detour now" with "wait for the link" |
| Entanglement generation was unrealistically fast (10 units) | Default raised to 50 units, since it is the slowest step on real hardware (configurable) |
| SCQR sometimes detoured an operation on the critical path | Ties are broken by criticality, and commits go most-critical-first (same rule for all methods) |
| Shared endpoint qubits made every alternative look infeasible | A reroute is infeasible only if it creates or worsens an overload |
| Full simulation of big routed circuits hung | Tiered validation: full simulation when small, compositional when large, with a time limit |
| Random failures were visible to the planner | The planner sees only *announced* events; random failures happen only at run time |
| Plans could be optimistic when link latency changed | Durations use the worst latency in force during the operation |
| Some reroutes (chosen while placing a delayed operation) were not counted | Now recorded and counted |
| False capacity alarms from the simulator's picosecond clock | Checks use the simulator's own clock and capacity log |

---

## 5. Results (all paired, identical inputs, mean ± 95% CI)

**Main benchmark:** 50 communication pairs × 50 runs; random 6-QPU networks
with link capacity 1–3.

| Metric (difference vs static) | SCQR | Global |
|---|---|---|
| Time lost to congestion (defer time) | **−155.7 ± 38.7** (lower in 41/50) | −154.2 ± 37.8 |
| Deferred operations | −1.9 ± 0.4 | −1.9 ± 0.4 |
| Makespan | −14.1 ± 14.6 (*not significant*) | −13.0 ± 16.2 |

| Average per run | static | global | SCQR |
|---|---|---|---|
| Operations reconsidered | 0 | 24.1 | **15.2** (37% fewer than global) |
| Operations rerouted | 0 | 4.7 | 4.3 |
| Mean route fidelity | 0.977 | 0.974 | 0.974 |
| Rerouting wall-clock time | 0.2 ms | 5.6 ms | 5.8 ms |
| Capacity violations | 0 | 0 | 0 |

**Job streams:** 12 jobs arriving over time, with a maintenance outage.

| Metric (difference vs static) | Low arrival rate | High arrival rate |
|---|---|---|
| Mean turnaround | **−117.5 ± 66.5** (9/10) | **−170.1 ± 80.2** (10/10) |
| Total completion time | −101 ± 140 (not significant) | **−338 ± 119** (10/10) |

**Run-time execution with random link failures:** no significant difference
between the methods (±80–100); failure randomness dominates.

**Interpretation.**
* SCQR reliably reduces congestion delay.
* It matches global rerouting's outcome while reconsidering far fewer
  operations.
* Its benefit grows with load (job streams at high arrival rate).
* It does not reduce total completion time in the single-circuit benchmark.
* Rerouting costs a little fidelity, because routes get longer.
* Its wall-clock rerouting cost is not lower than global's in this
  implementation.

---

## 6. Limitations (stated honestly)

**Modelling:**
* Entanglement generation is modelled by a duration (deterministic in
  planning, a success probability at run time), not by detailed photonics.
* Timings are abstract and not calibrated to a device.
* Gates inside a QPU are assumed to work between any two qubits.
* Classical messages are not capacity-limited.

**Algorithm:**
* SCQR only changes operations that are still pending; committed ones are
  never moved.
* It cannot help when every alternative path is equally congested (tree-like
  or saturated networks).

**Dynamic circuits:**
* Conditional operations are planned as if they always run (worst case).
* `while` loops are not supported.

**Validation:**
* Large circuits are validated compositionally, not by full simulation; the
  report states which method was used.

**Tools:**
* The NetSquid backend is unverified.
* Repartitioning is out of scope.

---

## 7. Where things are

```
SCQR/
├── src/scqr/            the framework (folders listed in Section 3)
├── tests/               120 automated tests (pytest)
├── examples/            example circuits, incl. examples/circuits/ (QASM) and multi_circuits.py
├── configs/             configuration files (default.yaml documents every setting)
├── experiments/         experiment definitions (benchmark, sweeps, streams, your circuits)
├── results/             experiment outputs (one folder per run)
└── docs/                ARCHITECTURE, ALGORITHM, SCQR_ALGORITHM.txt, CONFIGURATION,
                         EXPERIMENTS, HOW_TO_RUN_CIRCUITS, this overview
```

How to run everything: `docs/HOW_TO_RUN_CIRCUITS.md`. Exact algorithm in
pseudocode: `docs/SCQR_ALGORITHM.txt`.

---

## 8. Explaining it in two minutes

> Large quantum programs must be split across several quantum computers. Every
> gate between two of them needs entanglement sent over a network link, and
> links can only handle a few at a time, so they get congested.
>
> I built a framework that takes real quantum circuits, places their qubits on
> the machines, and plans every operation over time. It reserves exactly the
> network resources each operation needs and never allows a link to be
> overloaded.
>
> My method, SCQR, watches the planned load on every link. When a link goes
> above 60% utilization, it looks only at the operations using that link and
> moves them to a better path if one exists. Everything else is left alone.
> I compare it with always taking the shortest path, and with re-planning
> everything whenever congestion appears.
>
> I check that the distributed programs compute the same results as the
> originals, and I replay them in a quantum-network simulator.
>
> Over 50 randomised runs, SCQR cut the time lost to congestion substantially
> compared with shortest-path routing. It achieved the same result as
> re-planning everything while touching about 37% fewer operations. Under heavy
> multi-job load it also shortened total completion time. It did not
> significantly change completion time for single circuits, which I report as
> a limitation.

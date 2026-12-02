# Architecture

```
src/scqr/
├── __init__.py            public API: SCQREngine, SCQRConfig, SCQRResult
├── __main__.py / cli.py   command-line interface
├── engine.py              pipeline orchestration, execution modes, policy comparison
├── config.py              typed, validated YAML configuration
├── seeding.py             master seed -> named reproducible random streams
├── logging_utils.py       structured logging (console + JSON lines)
├── timing.py              wall-clock timing per pipeline stage
├── errors.py              exception hierarchy
├── metrics.py             research metrics
├── result.py              SCQRResult + JSON/CSV/QASM serialization
├── demos.py               deterministic congestion / deferral scenarios
├── circuit/               workload representation
│   ├── operations.py      canonical Operation model, supported gate set
│   ├── gates.py           canonical name <-> Qiskit gate
│   ├── parser.py          QuantumCircuit / operation list -> operations (+ per-instruction decomposition)
│   ├── dag.py             dependency DAG, layers, nominal timing, criticality (bottom level)
│   └── comm_graph.py      derived logical communication graph
├── hardware/
│   ├── topology.py        PhysicalQubit, QPU, Link (resource), NetworkTopology, file I/O
│   └── builders.py        preset / random (seeded) / file / explicit topologies
├── mapping/
│   ├── partition.py       sequential, round-robin, random, explicit, communication-aware partitioners
│   └── mapping.py         logical -> physical -> QPU mapping, recorded MappingChange
├── routing/
│   └── routes.py          Route (proposal), shortest / latency / fidelity / K-shortest, cache, avoidance
├── resources/
│   ├── durations.py       local operation durations
│   ├── demand.py          resource ids, remote timing model, ResourceDemand records
│   └── ledger.py          time-indexed tentative/committed reservations, U(r,t), capacity enforcement
├── scheduling/
│   ├── window.py          per-window Proposal / WindowContext shared with policies
│   ├── planner.py         windowed time- and resource-aware planner, deferral, repartitioning hook
│   └── plan.py            ScheduledOperation / ExecutionPlan (+ validation)
├── algorithm/
│   ├── congestion.py      utilization model, congestion levels, detector, CongestionEvent
│   ├── objective.py       SCQR route objective and candidate evaluation
│   ├── rerouting.py       static / global / SCQR selective policies, RerouteDecision explanations
│   └── repartitioning.py  selective repartitioning (independent switch)
├── backends/
│   ├── qiskit_routed.py   execution plan -> executable distributed Qiskit dynamic circuit
│   ├── network_sim.py     simulator-independent plan replay (PlanReplayer) + SimulationKernel interface
│   ├── sequence_backend.py SeQUeNCe kernel (open source; default, fully tested)
│   └── netsquid_backend.py NetSquid kernel (documented API; unverified until NetSquid is installed)
├── validation/
│   └── qiskit_validation.py original vs routed circuit (Aer), TVD test
├── experiments/
│   ├── workloads.py       workload registry + generators + circuit file loading
│   └── runner.py          sweeps x seeds x methods, CSV/JSON results, summaries
└── viz/
    └── plots.py           optional matplotlib figures
```

## Data flow

```
QuantumCircuit | [operations]
   │ CircuitParser.parse                    -> ParsedCircuit(original, normalized, operations)
   │ LogicalCommunicationGraph              -> derived weights (operation ids retained per edge)
   │ build_topology                         -> NetworkTopology (seed stream "topology")
   │ Partitioner.partition                  -> {logical: qpu} (seed stream "partition")
   ├──────────── PreparedWorkload (shared by every policy of a comparison) ───────────
   │ OperationDAG (per-run copy of operations)
   │ QubitMapping.from_partition            -> logical -> physical -> QPU
   │ Planner(policy).plan()                 -> PlanningOutcome
   │      proposals -> ReservationLedger (tentative)
   │      RoutingPolicy.on_congestion       -> CongestionDetector, RouteObjective, RerouteDecision
   │      commit / capacity reroute / defer -> ReservationLedger (committed, audited)
   │      SelectiveRepartitioner            -> MOVE operations, MappingChange
   │ ExecutionPlan (validated)
   │ RoutedCircuitBuilder -> QiskitValidator           (modes qiskit_simulation, full)
   │ PlanReplayer(kernel).run(plan)                    (modes network_simulation, netsquid, full)
   └ compute_metrics -> SCQRResult
```

## Module responsibilities

**circuit.operations** - `Operation` keeps identity fields (id, gate, logical
qubits, parameters, clbits, source instruction, decomposition origin) separate
from analysis fields (dependencies, predecessors/successors, layer, nominal
earliest start/duration, status). Repeated interactions stay distinct.

**circuit.parser** - Supported instructions pass through unchanged; any other
instruction is transpiled *on its own* into the supported basis, so ordering
and provenance (`source_index`, `decomposed_from`) are preserved. Control flow,
classical conditions and unbound parameters are rejected explicitly. Explicit
operation lists are converted to a `QuantumCircuit` first, so both inputs share
one path.

**circuit.dag** - Edges for qubit order, clbit order and barriers; ASAP layers;
nominal earliest start (local durations only - a lower bound before routing);
bottom level used as list-scheduling priority.

**circuit.comm_graph** - Weighted interaction graph (SWAP weighs 3 by default).
Used for partitioning and analysis only.

**hardware** - QPUs own data slots, communication qubits and local-gate slots.
Links carry capacity, latency, fidelity, error rate, availability and optional
capacity windows (time-varying `C(r,t)`). Reservations/occupancy are not stored
on links (single source of truth: the ledger).

**mapping** - Partitioners respect capacity and are deterministic for a seed.
`QubitMapping` derives the QPU from the physical qubit, so identities cannot
disagree; moves record `MappingChange`.

**routing** - `Route` is a frozen proposal with latency and estimated
end-to-end fidelity. Candidate sets are cached per topology version; dynamic
(congestion) costs are never cached.

**resources** - `DemandModel` turns (operation, route, start) into timing and
`ResourceDemand` records. `ReservationLedger` keeps per-resource reservations
sorted by start time (bisect + max-duration window for overlap queries),
computes peak/average utilization, refuses committed violations, lists release
times for deferral, and audits the final state.

**algorithm** - `CongestionDetector` evaluates projected utilization of pending
reservations; `RouteObjective` scores candidates; `rerouting` implements the
three policies; `repartitioning` proposes moves. None of them commits anything:
the planner owns commits.

**scheduling** - `Planner` implements the window loop, commit order,
capacity reroutes, deferral and moves, and validates the final plan.

**backends.qiskit_routed** - Builds an executable dynamic circuit with
per-QPU data and communication registers: remote gates by gate teleportation,
multi-hop routes by entanglement swapping, SWAP/MOVE by state teleportation,
classical feed-forward via `if_test`.

**backends.network_sim** - `PlanReplayer` replays a finished plan on a
discrete-event simulator through the `SimulationKernel` interface (timers,
single-hop quantum/classical transmission, Werner-pair creation, depolarizing
noise, Bell measurement, Pauli corrections, fidelity). It executes the same
protocol the planner's timing model describes - per-hop EPR generation, photon
flight over the link's quantum channel, entanglement swapping with outcomes
forwarded hop-by-hop over classical channels, then the teleportation protocol
with its two classical messages - and reports simulated start/end times,
early/late operations, measured end-to-end EPR fidelities (vs the analytic
Werner model), peak link/communication-qubit occupancy (half-open interval
semantics, as in the ledger), message/photon/swap counts and events processed.
The simulator never makes routing decisions.

**backends.sequence_backend** - SeQUeNCe kernel: `Timeline` (integer ps clock,
density-matrix quantum manager), one `Node` per QPU, one lossless
`QuantumChannel` and one `ClassicalChannel` per link direction (delay = link
latency), photons carrying quantum-manager keys, `Circuit` for Bell measurements
and corrections. SeQUeNCe's global formalism setting is restored after a run.

**backends.netsquid_backend** - the same kernel interface on NetSquid
(`pydynaa` scheduling, `QuantumChannel`/`ClassicalChannel` with fixed delays,
`qubitapi`). NetSquid requires registration and could not be installed in the
development environment, so this kernel is **unverified**; its tests run
automatically once NetSquid is installed.

**validation** - Compares the original circuit's output distribution (exact
when measurements are terminal) with the routed circuit's sampled distribution.

**experiments** - Registry of reproducible workloads; runner for sweeps x runs
x methods with one result directory per invocation.

## Design principles (enforced where)

| Principle | Enforcement |
|---|---|
| Circuit is the workload | parser keeps every instruction; `operations` / `source_index` |
| DAG preserves execution requirements | `OperationDAG`; `ExecutionPlan.validate` |
| Communication graph is derived | `LogicalCommunicationGraph` used only by partitioning/analysis |
| Links are resources | `Link` has no operation semantics; demand lives in the ledger |
| Candidate route != execution | `Route` (proposal) vs tentative vs committed reservation vs simulated event |
| Congestion from demand/capacity | `CongestionDetector` reads the ledger only |
| No committed violation | `ReservationLedger.commit` raises; `audit()` in `Planner._finish` |
| Selective changes only | `SelectiveReroutePolicy`; `result.reconsidered_operations` |
| The simulator simulates, SCQR decides | `PlanReplayer` consumes a finished `ExecutionPlan` |
| Reproducibility | `SeedManager` streams; seeds stored with results |

## Execution modes and cost separation

| Mode | Work | Typical cost driver |
|---|---|---|
| `routing_only` | parse, DAG, partition, mapping, initial routes | graph algorithms |
| `routing_plus_schedule` | + planner (SCQR) | ledger queries; scales to thousands of operations |
| `qiskit_simulation` | + routed circuit + Aer validation | quantum-state simulation (skipped above `validation.max_qubits`) |
| `network_simulation` | + discrete-event replay (SeQUeNCe or NetSquid) | discrete-event simulation |
| `full` | all | |

Wall-clock seconds per stage are reported as `time_<stage>_s` metrics
(`parsing`, `dag`, `communication_graph`, `partitioning`, `mapping`, `routing`,
`scheduling`, `congestion_analysis`, `rerouting`, `repartitioning`,
`qiskit_validation`, `network_simulation`).

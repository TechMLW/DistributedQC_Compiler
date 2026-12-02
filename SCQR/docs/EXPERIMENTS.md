# Experiments

## Running

```bash
python -m scqr experiment --config experiments/pairs50_runs50.yaml            # 50 pairs x 50 runs x 3 methods
python -m scqr experiment --config experiments/sweep_qpus_capacity.yaml      # parameter sweep
python -m scqr experiment --config experiments/pairs50_runs50.yaml --runs 5   # quick check
```

Each invocation creates **exactly one** directory,
`<results_dir>/<name>_<YYYYmmdd-HHMMSS>/` (or `--output DIR`, which must be
new or empty). Nothing else is created up front.

## Experiments on your own circuits

```yaml
experiment:
  workload:
    files: [../examples/circuits, my_circuits/*.qasm, ../examples/multi_circuits.py]  # relative to this file
    together: false      # true: all circuits as concurrent jobs on one shared system per run
    arrival_gap: 0       # with together: arrival spacing
```

* Every circuit is run with every method in every run, and rows carry a
  `circuit` column.
* `summary.csv` and `paired_vs_static.csv` are grouped per circuit.
* A circuit that fails is recorded as an error row and the others continue.
* See `experiments/my_circuits.yaml`.

## Dynamic experiments

```bash
python -m scqr experiment --config experiments/runtime_failures.yaml   # mode runtime_simulation, sweep over p
python -m scqr experiment --config experiments/stream_jobs.yaml        # streaming jobs, sweep over arrival rate
```

**Streaming workloads.** Add `workload.stream: {jobs, arrival_rate}`.
* Every run draws its own Poisson job sequence from its run seed, and all
  methods receive the same jobs.
* Sweep keys under `workload.stream.` vary the stream settings.
* Stream rows add `throughput`, `mean_admission_wait`, `mean_turnaround` and
  `max_turnaround`.

**Runtime experiments** (`mode: runtime_simulation`).
* Rows add the `rt_*` metrics: runtime makespan, reroutes, aborts, generation
  attempts and failures, link failures, admission wait, and occupancy
  violations (which must be 0).
* Random failures are drawn from the run seed's `dynamics` stream, so every
  method sees the same failures.

## Experiment file

```yaml
experiment:
  name: pairs50_runs50
  base_config: default.yaml          # SCQR config, relative to this file (or an inline mapping)
  config_overrides: {qpus.count: 6}  # dotted-path overrides of the base config
  master_seed: 2024
  runs: 50                           # independent runs per sweep point
  methods: [static, global, scqr]
  mode: routing_plus_schedule        # any execution mode
  results_dir: ../results
  save_traces: false                 # per-run schedules/events/reservations (JSON+CSV)
  save_figures: true
  workload:
    name: communication_pairs        # see `python -m scqr workloads`
    params: {num_qubits: 20, num_pairs: 50}
  sweep:                             # cartesian product
    qpus.count: [4, 6]               # any config path
    network.link_capacity: [1, 2, 4]
    workload.num_pairs: [25, 50]     # workload parameters use the `workload.` prefix
```

Sweepable dimensions include circuit size and gate density (workload params),
number of two-qubit operations (`workload.num_pairs`), QPU count and capacity
(`qpus.*`), topology density (`network.density`), link capacity and latency
(`network.link_capacity`, `network.latency`), congestion thresholds
(`congestion.threshold`, `congestion.trigger`) and seeds (`runs`, `master_seed`).

## Reproducibility

* `run_seed_i = SeedManager(master_seed).child("run<i>").master_seed`.
* Within a run every random component uses a named stream of `run_seed_i`
  (`topology`, `partition`, `workload`, `transpiler`, `qiskit`, `network_simulation`).
  Streams are derived with `numpy.random.SeedSequence(entropy=seed,
  spawn_key=(crc32(name),))`, so they do not depend on request order.
* All methods of a run share one `PreparedWorkload`: identical circuit,
  topology, initial partition/mapping, seed and resource configuration.
* `experiment.yaml` (resolved experiment + base configuration) and
  `seeds.json` (master seed and all run seeds) are written to the result
  directory; per-run results also carry their seed streams.
* Same experiment file + same software versions => identical metrics (only the
  `time_*_s` wall-clock columns differ). This is tested in
  `tests/test_experiments_cli.py`.

## Result files

| File | Content |
|---|---|
| `experiment.yaml` | resolved configuration |
| `seeds.json` | master seed, run seeds, derivation rule |
| `runs.csv`, `runs.json` | one row per (sweep point, run, method): every scalar metric + status |
| `summary.csv` | mean, std, 95% CI (normal approximation) per sweep point and method |
| `paired_vs_static.csv` | per-run paired differences vs static routing: mean, CI, counts lower/equal/higher |
| `traces/pointNN/runNNN/<method>_*` | (if `save_traces`) result JSON, schedule, congestion events, rerouting decisions, deferrals, reservations, operation trace, routed circuit QASM |
| `figures/` | (if `save_figures`) per-metric distributions; result figures for run 0 |
| `experiment_log.jsonl` | structured decision log |

A failed run is recorded as a row with `status: error: ...` - never dropped.

## Metrics

See `src/scqr/metrics.py` for exact definitions. Key columns: `makespan`,
`total_latency`, `routing_overhead_hops`, `peak_utilization`,
`average_utilization`, `congestion_events`, `rerouted_operations`,
`reroute_rate`, `reconsidered_operations` (selectivity), `deferred_operations`,
`total_defer_time`, `max_queue_length`, `capacity_violations` (must be 0),
`projected_capacity_violations`, `repartition_events`, `moved_qubits`,
`mean_route_fidelity`, `netsim_*` (discrete-event simulation), and `time_<stage>_s`.

## Interpreting results

* Compare methods with `paired_vs_static.csv`: inputs are identical per run,
  so paired differences remove topology/workload variance.
* SCQR can only improve on static routing where alternative paths with spare
  capacity exist. On tree-like or uniformly saturated networks every
  alternative is equally congested; SCQR then (correctly) declines to reroute
  and its results equal static routing's.
* Rerouting trades congestion against longer routes (more swaps, more classical
  latency, lower estimated fidelity). Whether this shortens the makespan
  depends on whether the affected operations lie on the critical path; report
  measured numbers, not expectations.
* `time_rerouting_s` and `reconsidered_operations` quantify SCQR's compiler-cost
  advantage over global rerouting.

## Large circuits

Use `mode: routing_plus_schedule` (or `routing_only`) for large sweeps. Routed
circuit simulation is skipped above `validation.max_qubits`, and the planner's
cost is independent of quantum-state simulation cost.

## Measured performance (routing_plus_schedule, one machine, 2026-10-05)

`communication_pairs` workloads, random topology (density 0.4, link capacity 2-4):

| Circuit | Remote ops | static (sched + reroute) | global | SCQR | Ops reconsidered (global / SCQR) |
|---|---|---|---|---|---|
| 64 qubits, 1,114 ops, 8 QPUs | 355 | 0.09 s | 0.6 s | 0.8 s | 355 / 265 |
| 128 qubits, 4,177 ops, 16 QPUs | 1,703 | 0.6 s | 6.2 s | 9.4 s | 1,701 / 1,246 |

SCQR re-evaluates fewer operations than global rerouting, but its wall-clock
rerouting time is higher. Its best-improvement loop re-scores the affected set
after every accepted move. Incremental re-scoring is an open optimisation.
Per-stage times are in the `time_*_s` metrics of every run.

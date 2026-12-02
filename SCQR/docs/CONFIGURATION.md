# Configuration

Configuration is YAML, loaded into typed dataclasses (`src/scqr/config.py`) and
validated. **Unknown keys are errors.** Every value can be overridden:

```python
SCQREngine.from_config("configs/default.yaml", overrides={"scqr.selective": False, "qpus.count": 6})
```
```bash
python -m scqr run --circuit examples/basic.py --set scqr.repartitioning=true --set qpus.count=6
```

Files in `configs/`:

| File | Purpose |
|---|---|
| `default.yaml` | every key with its default |
| `topology.yaml` | explicit topology file (`network.topology: file`) |
| `file_topology.yaml` | config that uses `topology.yaml` |
| `acceptance.yaml` | first acceptance scenario (8 qubits, 4 QPUs) |
| `demo_congestion.yaml`, `demo_deferral.yaml` | the deterministic demos (generated from `scqr/demos.py`) |

Experiment definitions live in `experiments/`:
* `pairs50_runs50.yaml`: 50 communication pairs x 50 runs benchmark;
* `sweep_qpus_capacity.yaml`: parameter sweep;
* `runtime_failures.yaml`: stochastic EPR plus random failures;
* `stream_jobs.yaml`: Poisson job stream with maintenance.

Sections are grouped by role: **simulation** (`simulation`, `validation`,
`network_simulation`), **topology** (`qpus`, `network`), **algorithm** (`timing`,
`congestion`, `routing`, `partitioning`, `scqr`, `repartition`), **output**
(`output`). Experiment configuration is separate (`docs/EXPERIMENTS.md`).

## simulation
| key | default | meaning |
|---|---|---|
| `seed` | 12345 | master seed for every random stream |
| `mode` | `full` | `routing_only`, `routing_plus_schedule`, `network_simulation`, `qiskit_simulation`, `runtime_simulation`, `full`; `netsquid` = network simulation forced onto NetSquid |
| `time_unit` | `ns` | label of the time unit (network simulators run 1 unit = 1 ns) |
| `dt` | 1.0 | duration of one Qiskit `dt` (Delay instructions) |

## qpus
| key | default | meaning |
|---|---|---|
| `count` | 4 | number of QPUs (generated topologies) |
| `qubits_per_qpu` | 4 | data-qubit capacity |
| `communication_qubits` | 2 | qubits reserved for entanglement (resource `comm:Q`) |
| `local_gate_capacity` | null | concurrent local gates (null = `qubits_per_qpu`) |
| `auto_scale` | true | generated topologies: add QPUs when a circuit (or stream job) needs more data qubits than `count * qubits_per_qpu` (recorded in `result.notes`) |

## network
| key | default | meaning |
|---|---|---|
| `topology` | `random` | `random`, `line`, `ring`, `grid`, `star`, `full`, `file`, `explicit` |
| `topology_file` | null | YAML/JSON file (relative to the config file) |
| `density` | 0.4 | random: probability of each extra edge beyond a random spanning tree |
| `grid_columns` | null | grid width (default: ceil(sqrt(count))) |
| `link_capacity` | {4,12} | number or `{min, max}`; integer EPR-generation slots |
| `latency` | {5,30} | link latency (time units) |
| `fidelity` | {0.97,0.995} | Werner fidelity of generated pairs |
| `error_rate` | {0,0.01} | depolarizing probability of the quantum channel |
| `availability` | 1.0 | fraction of capacity usable |
| `qpus`, `links` | [] | explicit topology (`topology: explicit`), same schema as topology files |

Topology file schema:

```yaml
defaults: {qubits: 4, communication_qubits: 2, fidelity: 0.98}   # optional
qpus:   [{id: 0, qubits: 4, communication_qubits: 3, local_gate_capacity: 4}, ...]   # optional
links:
  - {source: 0, target: 1, capacity: 4, latency: 10, fidelity: 0.98, error_rate: 0.0,
     availability: 1.0, available: true,
     capacity_windows: [{start: 200, end: 400, capacity: 0}]}   # time-varying capacity
  - [1, 2, {capacity: 2, latency: 7}]                            # short form
```

## timing
| key | default | meaning |
|---|---|---|
| `single_qubit_gate` / `two_qubit_gate` / `measurement` / `reset` | 1 / 2 / 5 / 2 | local durations |
| `epr_generation` | 50 | EPR generation per hop (dominant remote cost on real hardware) |
| `entanglement_swap` | 3 | Bell measurement at a repeater QPU |
| `classical_processing` | 0 | per classical message processing time |
| `link_occupancy` | `generation` | link busy only while generating, or for the whole `operation` |
| `epr_pairs` | cx/cz/ecr 1, swap 2, move 1 | EPR pairs a remote gate consumes |

## congestion
| key | default | meaning |
|---|---|---|
| `threshold` | 0.60 | NORMAL/CONGESTED boundary |
| `saturation` | 1.00 | SATURATED level; above = capacity violation (projected only) |
| `trigger` | null | SCQR trigger (null = threshold) |
| `utilization_mode` | `peak` | `peak` or time-`average` utilization for detection (feasibility is always peak) |
| `monitored_resources` | [link, comm] | resource kinds that raise congestion events |

## routing
| key | default | meaning |
|---|---|---|
| `k_paths` | 3 | K for K-shortest candidates |
| `initial_metric` | `hops` | metric of the initial route (`hops`, `latency`, `fidelity`) |
| `candidate_metrics` | [hops, latency] | metrics whose K-shortest sets form the candidate pool |
| `max_extra_hops` | 3 | discard candidates longer than shortest + this |
| `use_cache` | true | cache candidate sets per topology version |

## partitioning
| key | default | meaning |
|---|---|---|
| `method` | `communication_aware` | or `sequential`, `round_robin`, `random`, `explicit` |
| `assignment` | {} | explicit `{logical: qpu}` |
| `refinement_passes` | 20 | KL-style move/swap refinement passes |
| `topology_aware` | true | weight cut edges by hop distance |

## scqr
| key | default | meaning |
|---|---|---|
| `enabled` | true | false = static routing (Baseline A) |
| `selective` | true | false = global rerouting (Baseline B) |
| `repartitioning` | false | enable selective repartitioning |
| `objective` | c 1.0, latency 0.25, hops 0.10, error 0.50, time 0.50 | weights of `J` |
| `min_improvement` | 0.01 | required objective improvement to reroute |
| `max_reroutes_per_op` | 1 | per window |
| `max_iterations_per_window` | 200 | safety bound of the SCQR loop |
| `capacity_policy` | `reroute_then_defer` | or `defer` (never reroute to resolve capacity) |
| `max_defer_retries` | 10000 | safety bound of deferral retries |

## repartition
| key | default | meaning |
|---|---|---|
| `persistence_windows` | 2 | consecutive congested windows forming a region |
| `max_moves_per_event` | 1 | moves per event |
| `candidate_limit` | 8 | candidate qubits evaluated |
| `min_gain` | 0.5 | required net gain |
| `move_cost_weight` | 1.0 | cost per hop of a move |
| `lookahead_operations` | null | limit of future operations considered |

## validation
| key | default | meaning |
|---|---|---|
| `qiskit_shots` | 4096 | shots for the routed circuit |
| `max_qubits` | 32 | skip simulation above this routed-circuit width |
| `tvd_tolerance` | 0.06 | minimum TVD threshold (raised to 4x expected sampling noise) |
| `simulator_method` | `matrix_product_state` | Aer method (`statevector`, `automatic`) |
| `strategy` | `auto` | `simulation` (whole routed circuit), `compositional` (verified gadgets + plan structure), `auto` (simulation when the routed circuit has at most `simulate_max_qubits` qubits and finishes within `timeout_s`, else compositional) |
| `simulate_max_qubits` | 20 | width limit for whole-circuit simulation under `auto` |
| `timeout_s` | 60 | time budget for whole-circuit simulation (run in a child process above 14 qubits) |

## network_simulation
| key | default | meaning |
|---|---|---|
| `backend` | `auto` | `sequence` (SeQUeNCe, open source), `netsquid` (registration required), `auto` (NetSquid if installed, else SeQUeNCe) |
| `formalism` | `density_matrix` | quantum-state formalism of the EPR resources (`ket_vector` only for ideal links) |
| `memory_coherence_time` | null | optional depolarizing decoherence of stored EPR halves: `p = 1 - exp(-t_wait / T)` |
| `required` | false | in `full` mode, fail instead of skipping when no simulator is installed |

## dynamics
| key | default | meaning |
|---|---|---|
| `events` | [] | `{time, link: [a, b], type: down\|up\|capacity\|latency, value?}` - announced (known to the planner) |
| `random_failures.rate` | 0.0 | Poisson failures per link per time unit (runtime only) |
| `random_failures.mean_downtime` | 200 | mean of the exponential downtime |
| `random_failures.horizon` | 100000 | failures are generated in `[0, horizon)` |

## runtime
| key | default | meaning |
|---|---|---|
| `epr_success_probability` | 1.0 | success probability per generation attempt (attempt length `epr_generation * p`) |
| `policy` | null | runtime policy `static` / `global` / `scqr` (null = planning policy) |
| `reroute_trigger` | `blocked` | `blocked`: reroute only when the planned route cannot be admitted; `congestion`: also when live utilization reaches the trigger |
| `reroute_in_flight` | true | abort and reroute operations with an undelivered hop on a failed link (not for static) |
| `max_attempts` | 1000000 | safety bound on generation attempts per hop |

## output
| key | default | meaning |
|---|---|---|
| `results_dir` | `results` | default results location |
| `save_figures` | false | |
| `log_level` | `INFO` | DEBUG, INFO, WARNING, ERROR |

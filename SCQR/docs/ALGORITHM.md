# SCQR algorithm

Selective Congestion-Triggered Qubit Rerouting (SCQR) decides *which inter-QPU
route each remote operation reserves* and *when*, so that network resources are
never over-committed, and changes the routes of **only** the operations that
consume a congested resource.

This document defines every quantity the implementation uses. Module paths
refer to `src/scqr/`.

---

## 1. Objects and their distinctions

| Concept | Meaning | Where |
|---|---|---|
| Operation | One concrete instruction of the workload (e.g. `CX(q0,q5)`), never merged | `circuit/operations.py` |
| Operation DAG | Qubit, clbit and barrier dependencies between operations | `circuit/dag.py` |
| Logical communication graph | *Derived* analysis: logical qubits, interaction weights | `circuit/comm_graph.py` |
| Physical qubit | A data-qubit slot `QPU<k>:p<i>` | `hardware/topology.py` |
| Link | A **resource**: an entanglement-generation channel between two QPUs | `hardware/topology.py` |
| Candidate route | A *proposal* `QPU0 -> QPU2 -> QPU5`; consumes nothing | `routing/routes.py` |
| Tentative reservation | A proposal placed in the ledger for projected-utilization analysis | `resources/ledger.py` |
| Committed reservation | Part of the execution plan; counts against capacity | `resources/ledger.py` |
| Executed operation | An event in the discrete-event simulation of the plan | `backends/network_sim.py` |

## 2. Remote-operation model

A two-qubit gate whose qubits are mapped to different QPUs `A != B` is executed
by **gate teleportation** (cat-entangler / cat-disentangler) over an end-to-end
EPR pair. Over route `A = n0 -> n1 -> ... -> nk = B`:

1. every hop generates an EPR pair in parallel:
   `t_epr = max_i (epr_generation + latency(n_i, n_{i+1}))`;
2. if `k > 1`, every intermediate QPU performs a Bell measurement (entanglement
   swapping) and the outcome travels to `B`:
   `t_swap = entanglement_swap + latency(n1..nk) + classical_processing`;
3. the teleportation protocol runs: `CX(ctrl, e_A)`, measure `e_A`, classical
   message to `B` (`L = latency(route)`), `X` correction, `CX(e_B, tgt)`,
   `H(e_B)`, measure `e_B`, classical message back, `Z` correction:
   `t_gate = 2*t_2q + 2*t_meas + 3*t_1q + 2L + 2*classical_processing`.

`CZ` replaces the local `CX(e_B, tgt)` by `CZ`; `ECR` is one CX plus local
single-qubit gates; a remote `SWAP` is two state teleportations (2 EPR pairs)
plus local swaps; a repartitioning `MOVE` is one teleportation plus a local swap
into a free data slot. Durations are configurable (`timing.*`).

## 3. Resource demand (definition)

For every operation and every resource it uses the planner creates a demand
record `(operation_id, resource_id, start_time, end_time, duration, demand)`
(`resources/demand.py`):

| Resource | Capacity `C` | Demand of a remote op with `p` EPR pairs |
|---|---|---|
| `link:A-B` | concurrent EPR generations (`floor(capacity * availability)`, optionally time-varying) | `p` during `[s, s + epr_generation + latency_hop)` (or the whole operation with `timing.link_occupancy: operation`) |
| `comm:Q` | communication qubits of QPU `Q` | endpoints: `p` for the whole operation; intermediates: `2p` during `[s, s + t_epr + entanglement_swap)` |
| `gate:Q` | concurrent local gates on QPU `Q` | local operations: 1 for their duration |

## 4. Utilization and congestion

For resource `r` over the interval `I` of a pending reservation:

```
U(r, I) = max_{t in I} D(r, t) / C(r, t)                       (peak, default)
U(r, I) = (1/|I|) * integral_I D(r, t) / C(r, t) dt            (average)
```

`D(r, t)` sums the demand of reservations active at `t` (half-open intervals);
*projected* utilization includes tentative reservations, *committed* utilization
does not. Levels (configurable, `congestion.*`):

| Utilization | Level |
|---|---|
| `U < threshold` (0.60) | NORMAL |
| `threshold <= U < saturation` | CONGESTED |
| `U == saturation` (1.00) | SATURATED |
| `U > saturation` | CAPACITY_VIOLATION - only ever *projected* (hypothetical) |

Congestion is never inferred from the communication graph. By default only
`link` and `comm` resources are monitored (`congestion.monitored_resources`);
`gate` slots are always capacity-enforced but saturate trivially when every
qubit of a QPU is busy, which rerouting cannot change.

**Absolute capacity rule.** `ReservationLedger.commit` raises
`CapacityViolationError` if any committed instant would exceed `U = 1`, and the
planner audits the final ledger (`ledger.audit()`); a plan with a violation is
rejected with `ValidationError`, never returned.

## 5. Planner (time-aware scheduling)

The DAG is processed in *scheduling windows* (ASAP dependency layers). Windows
only fix the processing order; start times are continuous.

```
for each window W:
  1. propose: ready(op) = max(end of predecessors, qubit availability)
     local op  -> tentative gate-slot reservation at ready(op)
     remote op -> initial route = shortest path (routing.initial_metric),
                  tentative link/comm reservations at ready(op)
     barrier   -> zero-duration sync point
  2. policy.on_congestion(W)            (static / global / SCQR, section 6)
  3. commit in order (ready, -criticality, id):
       fits committed capacity?           -> commit
       else, if alternatives allowed      -> lowest-cost route feasible *now* (capacity reroute)
       else                               -> defer (section 7)
  4. retry deferred operations FIFO
  5. optional selective repartitioning (section 8)
```

*Criticality* is the operation's DAG bottom level (longest nominal path to the
end of the circuit). It orders commits identically for every policy.

## 6. SCQR selective rerouting

When the projected utilization of a monitored resource reaches the trigger
(`congestion.trigger`, default = threshold):

1. **Identify** the congested resource `r` and its peak instant.
2. **Affected operations** = pending operations whose reservation on `r`
   is active at the peak instant (committed contributors are reported but never
   changed).
3. **Unrelated operations are not touched** - they are not even re-evaluated
   (`result.reconsidered_operations` records exactly which were).
4. **Alternatives**: K-shortest paths under each `routing.candidate_metrics`
   (filtered by `routing.max_extra_hops`) plus the shortest path avoiding `r`.
5. **Evaluate** each candidate with the objective

   ```
   J(route) = w_c*U_max + w_l*L + w_h*H + w_e*E + w_t*T
   ```

   * `U_max` - highest projected utilization over every resource the route uses
     (with this operation's own demand);
   * `L = (lat - min_lat) / max(min_lat, 1)` - relative extra latency;
   * `H` - extra hops beyond the topology's shortest hop distance;
   * `E = (F_best - F) / F_best` - relative loss of estimated end-to-end EPR
     fidelity (Werner parameters multiply across swaps);
   * `T = (wait + dur - min_completion) / max(min_dur, 1)` - execution-time
     impact, where `wait` is how long the route would have to wait until it fits.
     This makes the objective weigh *detouring now* against *waiting*.

   A candidate is feasible if it creates or worsens no overload relative to the
   current route (endpoint resources shared by all candidates are left to the
   commit phase).
6. **Select** the (operation, route) pair with the largest improvement
   `J(current) - J(alternative) >= scqr.min_improvement`; on equal improvement
   detour the *least critical* operation.
7. **Release** the operation's old tentative reservation.
8. **Place** the new tentative reservation.
9. **Recompute** utilization.
10. **Keep** the change (it was selected only if feasible and improving).
11. **Repeat** until no resource triggers or no improving move exists; each
    operation is rerouted at most `scqr.max_reroutes_per_op` times per window.

Every evaluation - applied or rejected - is a `RerouteDecision` with old route,
trigger resource, utilization before/after, all candidates with cost
breakdowns, the selected route and a reason. Example (congestion demo):

```
Operation 5 (CX(q2,q7)) requested communication from QPU0 to QPU2.
Initially selected route:  QPU0 -> QPU2
Link QPU0-QPU2 reached 1.50 utilization (projected).
Alternative route:         QPU0 -> QPU1 -> QPU2
Projected maximum utilization: 0.50 (was 1.50 on the old route)
Link QPU0-QPU2 utilization after the change: 1.00
The operation was selectively rerouted because the alternative was feasible and
reduced the SCQR objective from 1.500 to 0.965 (improvement 0.535 >= 0.01);
other pending operations were left unchanged.
```

### Baselines (identical inputs, identical objective and priority rule)

* **A - static** (`scqr.enabled: false`): initial shortest route only; congestion
  is recorded but never acted on; conflicts are deferred on the same route.
* **B - global** (`scqr.selective: false`): on any trigger in a window, every
  pending remote operation of the window is released and re-placed greedily
  (minimum `J`) in priority order.
* **C - SCQR** (default): section 6.

## 7. Deferral

If no feasible placement exists at `ready(op)` (no alternative, or
`scqr.capacity_policy: defer`), the operation enters the deferred queue. It is
retried at every later instant at which committed demand on any of its
resources decreases or capacity changes (`ledger.next_release_times`). The first
time a route fits it is committed. Recorded: wait (`defer_duration`), number of
placement attempts (`defer_retries`), blocking resource, and the time-based
queue length (maximum number of operations waiting simultaneously). If the
demand can never fit (e.g. a SWAP needing 2 EPR pairs on capacity-1 links) a
`SchedulingError` is raised - capacity is never exceeded to keep going.

## 8. Selective repartitioning (optional, `scqr.repartitioning: true`)

1. A resource is a *congested region* after triggering in
   `repartition.persistence_windows` consecutive windows.
2. Candidate qubits: qubits of operations in that region's congestion events,
   with future interactions (limit `repartition.candidate_limit`).
3. Targets: QPUs with a free physical qubit (capacity respected).
4. Future cost: `cost(q at X) = sum over remaining 2q ops (q,p) of pair_cost(X, QPU(p))`,
   `pair_cost(X,Y) = hops(X,Y) * (1 + mean recent utilization along the shortest X-Y route)`.
5. Net gain `= cost_before - cost_after - move_cost_weight * hops(src, dst)`.
6. At most `repartition.max_moves_per_event` moves with gain `>= min_gain`.
7. A `MOVE` operation (teleportation) is scheduled after the qubit's last
   operation and after the target slot is free; the mapping changes at its end
   (`MappingChange` in the trace); later operations of that qubit are scheduled
   against the new mapping.

## 9. Correctness of the plan

* `ExecutionPlan.validate` checks dependency order and per-qubit exclusivity.
* `ReservationLedger.audit` checks every committed instant against capacity.
* The routed Qiskit circuit (gate teleportation, entanglement swapping, moves,
  classical feed-forward) is simulated with Aer and compared with the original
  circuit (`validation/qiskit_validation.py`).

## 10. Dynamic circuits (classical feed-forward)

*Parsing* (`circuit/parser.py`) flattens control flow into conditional
operations whose condition is a Qiskit classical expression over the original
circuit's clbits and registers:

| Construct | Conditions given to its operations |
|---|---|
| `if_test(c)` / `else` | `c` / `!c` (nested blocks: AND) |
| `switch(t)` cases `v1, v2` | `t == v1 or t == v2`; default case = negation of all listed cases |
| `for_loop(range)` | unrolled, the loop parameter bound per iteration |
| `box` | inlined |
| `while_loop`, `break`, `continue` | rejected (data-dependent iteration count) |

A block may not write a clbit its own condition reads. Otherwise evaluating
the condition per operation would differ from evaluating it once at block
entry.

*DAG.* A conditional operation depends on the last measurement writing any
clbit it reads (read-after-write). A later measurement into such a clbit waits
for every conditional reader (write-after-read).

*Scheduling.* The planner records which QPU measured each clbit and when. A
conditional operation may only start once the bits have travelled to every QPU
that executes it:

```
ready >= measured_at + shortest_latency(QPU_measure -> QPU_op) + classical_processing
```

Conditional operations are scheduled and reserved **as if they execute**,
i.e. conservatively. This keeps every outcome branch within capacity.

*Routed circuit.* Each conditional scheduled operation is emitted inside
`if_test(<original condition>)`. For a remote gate, that includes its whole
entanglement and teleportation protocol. Validation samples the original and
routed circuits in Aer.

## 11. Dynamic networks

`hardware/dynamics.py` builds a piecewise timeline per link from:

* announced events: `down`, `up`, `capacity`, `latency`;
* random failures: Poisson arrivals at `rate` per link, with exponential
  downtimes.

How each part of the system uses it:

* **Planner.** It sees only *announced* events. A link's capacity profile
  becomes `C(r,t) = 0` while it is down, merged with any static capacity
  windows. SCQR therefore sees an outage as an unavailable resource and
  reroutes the affected operations; static routing defers them until the link
  returns. A permanent outage with no alternative raises `SchedulingError`.
* **Latency changes.** A remote operation's duration is computed with the
  maximum latency in force during it. Because the duration itself depends on
  latency, this is iterated to a fixed point, so plans stay conservative.
* **Replay.** The simulator applies latency changes to its channels.
* **Runtime simulation.** All events, including random failures, happen inside
  the simulation (§13).

## 12. Streaming workloads

`scheduling/stream.py` processes jobs in arrival order:

1. **Admission.** A job is admitted at `max(arrival, earliest time n data slots are free)`.
2. **Placement.** The configured partitioner places it on the QPUs, restricted
   to the free slots.
3. **Planning.** The regular planner schedules it with
   `release_time = admission` against **one shared reservation ledger**, so
   jobs contend for the network.
4. **Release.** Its slots are released at its completion time.

Operation and logical-qubit ids are offset per job, so they are globally unique.
Metrics: throughput, admission wait, turnaround, plus all congestion and
rerouting metrics.

## 13. Runtime SCQR (`runtime_simulation`)

`backends/runtime.py` **executes** the plan in the discrete-event simulator
(SeQUeNCe kernel):

1. An operation becomes ready when its dependencies complete (ASAP).
2. **Admission control.** It must acquire every resource of its route *now*:
   link generation slots, plus communication qubits at the endpoints and
   intermediates. The live capacity is the link's current capacity, or 0 if
   it is down. Capacity is never exceeded; occupancy is audited against the
   capacity changes as the simulator applied them.
3. **Route choice:**
   * *static* uses the planned route and waits until it is admissible;
   * *SCQR*, if the planned route is blocked (or, with
     `runtime.reroute_trigger: congestion`, if its live utilization would reach
     the trigger), scores every candidate with the live objective
     `w_c·U_max + w_l·L + w_h·H + w_e·E`. A route with an announced outage
     during the operation's expected duration counts as infeasible. SCQR
     switches to the best feasible candidate if it improves the objective by
     at least `min_improvement`, and otherwise waits;
   * *global* also re-evaluates every waiting remote operation whenever a
     reroute happens.
4. **Stochastic entanglement.** Each hop runs attempts of length
   `epr_generation · p`, each succeeding with probability `p`, so the mean
   generation time equals the planner's assumption. Attempts fail while the
   link is down.
5. **Failures.** When a link goes down, SCQR and global abort the in-flight
   operations that still have an undelivered hop on it: callbacks are guarded
   by an epoch counter, resources are released and EPR halves discarded. They
   are then re-admitted on an avoiding route. Static routing keeps retrying
   until the link returns.

Every runtime reroute is a `RuntimeDecision` with an explanation, e.g.
*"Rerouted at t=20 because a link of 0->2 failed while the operation was
generating entanglement; 0->1->2 is feasible now with objective 0.933 (old
route: unavailable)."*

## 14. Validation at scale

Simulating the whole routed circuit costs time exponential in its width (data
plus communication qubits). `validation.strategy: auto` therefore picks a tier:

| Routed circuit | Check |
|---|---|
| at most 14 qubits | whole-circuit simulation in process |
| 15 to `simulate_max_qubits` (20) | whole-circuit simulation in a child process, limited to `timeout_s` |
| wider, or over the time limit | **compositional** validation |

Compositional validation:

1. **Gadget verification.** Each distinct gadget the plan uses (gate type x
   route length) is built by the same builder code. Random product states are
   prepared, the gadget is applied, then the inverse of (ideal gate o
   preparation). The data qubits must return to `|0..0>` in every shot, which
   covers all classical feed-forward branches, over several random inputs.
2. **Plan structure.** Every circuit operation appears exactly once, in
   dependency order, with per-qubit exclusivity. Its physical qubits must equal
   the logical -> physical mapping in force at that point (following every
   MOVE), and remote routes must join the right QPUs.

Each operation is then realised by a verified gadget on the right qubits, in a
valid order, which establishes equivalence without simulating the whole
circuit. The report records `level: compositional` so it is never confused with
a sampling comparison. A broken gadget is detected; the test suite injects one.

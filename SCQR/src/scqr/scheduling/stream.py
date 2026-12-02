"""Streaming workloads: jobs (circuits) arriving over time on a shared distributed system.

For every job, in arrival order:

1. **Admission** - the job needs ``n`` data qubits; it is admitted at
   ``max(arrival, earliest time n physical slots are free)``.
2. **Placement** - its logical qubits are partitioned (configured partitioner,
   communication-aware by default) onto the QPUs *restricted to the slots free
   at admission*, then mapped to those slots.
3. **Planning** - the regular SCQR planner schedules the job with
   ``release_time = admission`` against the **shared** reservation ledger, so
   the job contends for links and communication qubits with every job planned
   before it (committed reservations of earlier jobs are never moved).
4. **Release** - its slots become free when its last operation ends.

Operation ids and logical-qubit ids are offset per job so they are globally
unique (``job.operation_offset`` / ``job.logical_offset``). Selective
repartitioning is disabled in streaming mode (moves would have to coordinate
slot ownership across jobs).
"""

from __future__ import annotations

import dataclasses
import types
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from qiskit import QuantumCircuit

from scqr.algorithm.rerouting import make_policy
from scqr.circuit.comm_graph import LogicalCommunicationGraph
from scqr.circuit.dag import OperationDAG
from scqr.circuit.parser import CircuitParser, ParsedCircuit
from scqr.config import SCQRConfig
from scqr.errors import SchedulingError
from scqr.hardware.dynamics import NetworkDynamics
from scqr.hardware.topology import QPU, NetworkTopology, PhysicalQubit
from scqr.logging_utils import get_logger
from scqr.mapping.mapping import QubitMapping
from scqr.mapping.partition import PARTITION_STREAM, make_partitioner
from scqr.resources.demand import DemandModel
from scqr.resources.durations import DurationModel
from scqr.routing.routes import RouteGenerator
from scqr.scheduling.plan import ExecutionPlan
from scqr.scheduling.planner import Planner, PlanningOutcome, build_ledger
from scqr.seeding import SeedManager
from scqr.timing import StageTimer

LOG = get_logger("scheduling.stream")
JOB_STREAM = "jobs"


@dataclass
class Job:
    job_id: int
    arrival: float
    workload: QuantumCircuit | Sequence[Any]
    name: str = ""


@dataclass
class JobRecord:
    job_id: int
    name: str
    arrival: float
    admission: float
    end: float
    num_qubits: int
    operation_offset: int
    logical_offset: int
    partition: dict[int, int]
    slots: list[str]
    parsed: ParsedCircuit
    dag: OperationDAG
    outcome: PlanningOutcome

    @property
    def wait(self) -> float:
        return self.admission - self.arrival

    @property
    def turnaround(self) -> float:
        return self.end - self.arrival

    @property
    def first_start(self) -> float:
        return min((s.start for s in self.outcome.plan.operations.values()), default=self.admission)

    def summary(self) -> dict[str, Any]:
        o = self.outcome
        return {"job_id": self.job_id, "name": self.name, "arrival": self.arrival, "admission": self.admission,
                "first_start": self.first_start, "end": self.end, "admission_wait": self.wait,
                "turnaround": self.turnaround, "num_qubits": self.num_qubits,
                "operation_offset": self.operation_offset, "logical_offset": self.logical_offset,
                "operations": len(self.dag.operations), "remote_operations": sum(
                    s.kind.value == "remote" for s in o.plan.operations.values()),
                "congestion_events": len(o.congestion_events), "rerouted_operations": len(o.reroutes),
                "deferred_operations": sum(d.defer_duration > 1e-9 for d in o.deferrals),
                "defer_time": sum(d.defer_duration for d in o.deferrals),
                "partition": self.partition, "slots": self.slots}


@dataclass
class StreamOutcome:
    jobs: list[JobRecord]
    ledger: Any
    combined_plan: ExecutionPlan
    combined_operations: dict[int, Any] = field(default_factory=dict)

    def replay_dag(self) -> types.SimpleNamespace:
        """Minimal DAG view (operations with their predecessors) for the network-simulation replay."""
        return types.SimpleNamespace(operations=self.combined_operations)


def poisson_jobs(num_jobs: int, arrival_rate: float, workload: str, params: dict[str, Any],
                 rng: np.random.Generator, start: float = 0.0) -> list[Job]:
    """``num_jobs`` jobs with exponential inter-arrival times (``arrival_rate`` jobs per time unit)."""
    from scqr.experiments.workloads import build_workload
    if arrival_rate <= 0:
        raise SchedulingError("arrival_rate must be positive")
    t, jobs = start, []
    for j in range(num_jobs):
        jobs.append(Job(j, t, build_workload(workload, rng, **params), name=f"{workload}#{j}"))
        t += float(rng.exponential(1.0 / arrival_rate))
    return jobs


class StreamPlanner:
    def __init__(self, cfg: SCQRConfig, topology: NetworkTopology, route_gen: RouteGenerator, seeds: SeedManager,
                 dynamics: NetworkDynamics | None = None, timer: StageTimer | None = None) -> None:
        if cfg.scqr.repartitioning:
            LOG.warning("selective repartitioning is disabled for streaming workloads")
            cfg = cfg.with_overrides({"scqr.repartitioning": False})
        self.cfg = cfg
        self.topology = topology
        self.route_gen = route_gen
        self.seeds = seeds
        self.dynamics = dynamics
        self.timer = timer or StageTimer()

    def run(self, jobs: Sequence[Job]) -> StreamOutcome:
        cfg, topo = self.cfg, self.topology
        ledger = build_ledger(DemandModel(topo, cfg.timing, self.dynamics), topo, self.dynamics)
        slot_free: dict[PhysicalQubit, float] = {p: 0.0 for q in topo.qpus.values() for p in q.physical_qubits}
        need = int(cfg.timing.epr_pairs.get("swap", 2))
        parser = CircuitParser(dt=cfg.simulation.dt, seed=self.seeds.int_seed("transpiler"),
                               decompose_swaps=any(l.effective_capacity < need for l in topo.links.values()))
        partitioner = make_partitioner(cfg.partitioning)
        records: list[JobRecord] = []
        op_offset = q_offset = 0
        merged_ops: dict[int, Any] = {}
        merged_sched: dict[int, Any] = {}
        initial_map: dict[str, Any] = {}
        final_map: dict[str, Any] = {}
        for job in sorted(jobs, key=lambda j: (j.arrival, j.job_id)):
            with self.timer.stage("parsing"):
                parsed = parser.parse(job.workload)
            n = parsed.num_qubits
            if n > len(slot_free):
                raise SchedulingError(f"job {job.job_id} needs {n} qubits but the system has {len(slot_free)}")
            free_times = sorted(slot_free.values())
            admission = max(job.arrival, free_times[n - 1])
            available = sorted((p for p, t in slot_free.items() if t <= admission + 1e-9),
                               key=lambda p: (p.qpu_id, slot_free[p], p.index))
            per_qpu: dict[int, list[PhysicalQubit]] = {}
            for p in available:
                per_qpu.setdefault(p.qpu_id, []).append(p)
            view = NetworkTopology([QPU(q, len(per_qpu.get(q, [])), qpu.communication_qubits,
                                        qpu.local_gate_capacity) for q, qpu in topo.qpus.items()],
                                   [dataclasses.replace(l) for l in topo.links.values()])
            with self.timer.stage("partitioning"):
                comm = LogicalCommunicationGraph(parsed.operations, n)
                part = partitioner.partition(n, comm, view, self.seeds.generator(f"{PARTITION_STREAM}:job{job.job_id}"))
            placement: dict[int, PhysicalQubit] = {}
            used: dict[int, int] = {}
            for l in sorted(part):
                q = part[l]
                placement[l + q_offset] = per_qpu[q][used.get(q, 0)]
                used[q] = used.get(q, 0) + 1
            ops = [dataclasses.replace(op, operation_id=op.operation_id + op_offset,
                                       logical_qubits=tuple(x + q_offset for x in op.logical_qubits),
                                       dependencies=[], predecessors=(), successors=())
                   for op in parsed.operations]
            dag = OperationDAG(ops, DurationModel(cfg.timing))
            mapping = QubitMapping(topo, placement)
            planner = Planner(cfg, topo, dag, mapping, self.route_gen, make_policy(cfg.scqr), self.timer,
                              dynamics=self.dynamics, ledger=ledger, release_time=admission,
                              move_id_start=op_offset + len(ops))
            outcome = planner.plan()
            end = max(outcome.plan.makespan, admission)
            for slot in placement.values():
                slot_free[slot] = end
            records.append(JobRecord(job.job_id, job.name or f"job{job.job_id}", job.arrival, admission, end, n,
                                     op_offset, q_offset, part, [p.id for p in placement.values()], parsed, dag,
                                     outcome))
            LOG.info(f"job {job.job_id} ({job.name}): arrival {job.arrival:g}, admitted {admission:g}, "
                     f"finished {end:g} on slots {[p.id for p in placement.values()]}")
            merged_ops.update(dag.operations)
            merged_sched.update(outcome.plan.operations)
            initial_map.update(outcome.plan.initial_mapping)
            final_map.update(outcome.plan.final_mapping)
            op_offset += len(ops) + 1
            q_offset += n
        problems = ledger.audit()
        if problems:  # pragma: no cover - each planner audits too
            raise SchedulingError("stream plan violates capacity: " + "; ".join(problems[:5]))
        policy = make_policy(cfg.scqr).name
        combined = ExecutionPlan(policy, merged_sched, [], initial_map, final_map)
        return StreamOutcome(records, ledger, combined, merged_ops)

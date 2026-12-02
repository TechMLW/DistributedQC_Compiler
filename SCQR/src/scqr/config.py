"""Typed configuration for SCQR.

Configuration is split into sections that mirror the separation required by the
framework design:

* simulation configuration  -> :class:`SimulationConfig`, :class:`NetworkSimulationConfig`,
  :class:`ValidationConfig`
* topology configuration    -> :class:`QPUConfig`, :class:`NetworkConfig`
* algorithm configuration   -> :class:`TimingConfig`, :class:`CongestionConfig`,
  :class:`RoutingConfig`, :class:`PartitioningConfig`, :class:`SCQRAlgorithmConfig`,
  :class:`RepartitionConfig`
* output configuration      -> :class:`OutputConfig`

Experiment configuration lives in :mod:`scqr.experiments.config`.

All sections are dataclasses that validate their values. Unknown keys in YAML
input are rejected so that typos never silently fall back to defaults.
"""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml

from scqr.errors import ConfigurationError

# "netsquid" is an alias of "network_simulation" that forces the NetSquid backend.
# "runtime_simulation" executes the plan in the discrete-event simulator with runtime adaptivity
# (stochastic entanglement, link failures, online rerouting) instead of replaying it.
EXECUTION_MODES = ("routing_only", "routing_plus_schedule", "network_simulation", "netsquid", "qiskit_simulation",
                   "runtime_simulation", "full")
NETWORK_BACKENDS = ("auto", "sequence", "netsquid")
TOPOLOGY_KINDS = ("random", "line", "ring", "grid", "star", "full", "file", "explicit")
PARTITION_METHODS = ("communication_aware", "sequential", "round_robin", "random", "explicit")
ROUTE_METRICS = ("hops", "latency", "fidelity")
UTILIZATION_MODES = ("peak", "average")
LINK_OCCUPANCY_MODES = ("generation", "operation")
CAPACITY_POLICIES = ("reroute_then_defer", "defer")


@dataclass
class ValueRange:
    """A closed numeric interval used for randomly generated topology parameters.

    A scalar in YAML is interpreted as ``min == max``.
    """

    min: float
    max: float

    def __post_init__(self) -> None:
        if self.min > self.max:
            raise ConfigurationError(f"range min {self.min} exceeds max {self.max}")

    @classmethod
    def coerce(cls, value: Any, name: str) -> "ValueRange":
        if isinstance(value, ValueRange):
            return value
        if isinstance(value, (int, float)):
            return cls(float(value), float(value))
        if isinstance(value, Mapping) and set(value) <= {"min", "max"} and value:
            lo = value.get("min", value.get("max"))
            hi = value.get("max", value.get("min"))
            return cls(float(lo), float(hi))
        raise ConfigurationError(f"{name}: expected a number or {{min, max}} mapping, got {value!r}")

    @property
    def is_fixed(self) -> bool:
        return self.min == self.max


@dataclass
class SimulationConfig:
    seed: int = 12345
    mode: str = "full"
    time_unit: str = "ns"
    dt: float = 1.0  # duration of one Qiskit 'dt' in time units (for Delay instructions)

    def validate(self) -> None:
        if self.mode not in EXECUTION_MODES:
            raise ConfigurationError(f"simulation.mode must be one of {EXECUTION_MODES}, got {self.mode!r}")
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ConfigurationError("simulation.seed must be a non-negative integer")
        if self.dt <= 0:
            raise ConfigurationError("simulation.dt must be positive")


@dataclass
class QPUConfig:
    count: int = 4
    qubits_per_qpu: int = 4
    communication_qubits: int = 2
    local_gate_capacity: int | None = None  # None -> qubits_per_qpu concurrent local gates
    # generated topologies only: add QPUs when a circuit needs more data qubits than count * qubits_per_qpu
    auto_scale: bool = True

    def validate(self) -> None:
        if self.count < 1:
            raise ConfigurationError("qpus.count must be >= 1")
        if self.qubits_per_qpu < 1:
            raise ConfigurationError("qpus.qubits_per_qpu must be >= 1")
        if self.communication_qubits < 0:
            raise ConfigurationError("qpus.communication_qubits must be >= 0")
        if self.local_gate_capacity is not None and self.local_gate_capacity < 1:
            raise ConfigurationError("qpus.local_gate_capacity must be >= 1 when set")


@dataclass
class NetworkConfig:
    topology: str = "random"
    topology_file: str | None = None
    density: float = 0.4  # random topology: probability of each extra (non-tree) edge
    grid_columns: int | None = None
    link_capacity: ValueRange = field(default_factory=lambda: ValueRange(4, 12))
    latency: ValueRange = field(default_factory=lambda: ValueRange(5, 30))
    fidelity: ValueRange = field(default_factory=lambda: ValueRange(0.97, 0.995))
    error_rate: ValueRange = field(default_factory=lambda: ValueRange(0.0, 0.01))
    availability: float = 1.0
    # explicit topology description (topology: explicit); same schema as topology files
    qpus: list[dict[str, Any]] = field(default_factory=list)
    links: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.link_capacity = ValueRange.coerce(self.link_capacity, "network.link_capacity")
        self.latency = ValueRange.coerce(self.latency, "network.latency")
        self.fidelity = ValueRange.coerce(self.fidelity, "network.fidelity")
        self.error_rate = ValueRange.coerce(self.error_rate, "network.error_rate")

    def validate(self) -> None:
        if self.topology not in TOPOLOGY_KINDS:
            raise ConfigurationError(f"network.topology must be one of {TOPOLOGY_KINDS}, got {self.topology!r}")
        if self.topology == "file" and not self.topology_file:
            raise ConfigurationError("network.topology 'file' requires network.topology_file")
        if self.topology == "explicit" and not self.links:
            raise ConfigurationError("network.topology 'explicit' requires network.links")
        if not 0.0 <= self.density <= 1.0:
            raise ConfigurationError("network.density must be in [0, 1]")
        if self.link_capacity.min < 0:
            raise ConfigurationError("network.link_capacity must be >= 0")
        if self.latency.min < 0:
            raise ConfigurationError("network.latency must be >= 0")
        if not (0.25 <= self.fidelity.min and self.fidelity.max <= 1.0):
            raise ConfigurationError("network.fidelity must lie in [0.25, 1]")
        if not (0.0 <= self.error_rate.min and self.error_rate.max <= 1.0):
            raise ConfigurationError("network.error_rate must lie in [0, 1]")
        if not 0.0 <= self.availability <= 1.0:
            raise ConfigurationError("network.availability must lie in [0, 1]")


@dataclass
class TimingConfig:
    """Durations (in simulation time units) of primitive actions.

    The remote-operation timing model built from these values is documented in
    ``docs/ALGORITHM.md`` and implemented in :mod:`scqr.resources.demand`.
    """

    single_qubit_gate: float = 1.0
    two_qubit_gate: float = 2.0
    measurement: float = 5.0
    reset: float = 2.0
    # Entanglement generation dominates remote-gate cost on real hardware (heralded, probabilistic
    # generation is orders of magnitude slower than local gates), so it is the longest default duration.
    epr_generation: float = 50.0
    entanglement_swap: float = 3.0
    classical_processing: float = 0.0
    link_occupancy: str = "generation"
    # number of EPR pairs a remote instance of each gate consumes
    epr_pairs: dict[str, int] = field(default_factory=lambda: {"cx": 1, "cz": 1, "ecr": 1, "swap": 2, "move": 1})

    def validate(self) -> None:
        for name in ("single_qubit_gate", "two_qubit_gate", "measurement", "reset", "epr_generation",
                     "entanglement_swap", "classical_processing"):
            if getattr(self, name) < 0:
                raise ConfigurationError(f"timing.{name} must be >= 0")
        if self.link_occupancy not in LINK_OCCUPANCY_MODES:
            raise ConfigurationError(f"timing.link_occupancy must be one of {LINK_OCCUPANCY_MODES}")
        for gate, pairs in self.epr_pairs.items():
            if not isinstance(pairs, int) or pairs < 1:
                raise ConfigurationError(f"timing.epr_pairs[{gate}] must be a positive integer")
        for required in ("cx", "cz", "ecr", "swap", "move"):
            if required not in self.epr_pairs:
                raise ConfigurationError(f"timing.epr_pairs must define '{required}'")


@dataclass
class CongestionConfig:
    threshold: float = 0.60     # NORMAL / CONGESTED boundary
    saturation: float = 1.00    # SATURATED level; anything above is a capacity violation
    trigger: float | None = None  # SCQR trigger level; defaults to ``threshold``
    utilization_mode: str = "peak"
    # resource kinds whose utilization can raise congestion events / trigger SCQR.
    # Local gate slots ("gate") are always capacity-enforced but are not monitored by default:
    # with capacity == qubits they saturate whenever every qubit is busy, which rerouting cannot change.
    monitored_resources: list[str] = field(default_factory=lambda: ["link", "comm"])

    @property
    def trigger_level(self) -> float:
        return self.threshold if self.trigger is None else self.trigger

    def validate(self) -> None:
        if not 0.0 < self.threshold <= self.saturation:
            raise ConfigurationError("congestion.threshold must lie in (0, saturation]")
        if self.saturation <= 0:
            raise ConfigurationError("congestion.saturation must be positive")
        if not 0.0 < self.trigger_level <= self.saturation:
            raise ConfigurationError("congestion.trigger must lie in (0, saturation]")
        if self.utilization_mode not in UTILIZATION_MODES:
            raise ConfigurationError(f"congestion.utilization_mode must be one of {UTILIZATION_MODES}")
        if not self.monitored_resources or not set(self.monitored_resources) <= {"link", "comm", "gate"}:
            raise ConfigurationError("congestion.monitored_resources must be a non-empty subset of link, comm, gate")


@dataclass
class RoutingConfig:
    k_paths: int = 3
    initial_metric: str = "hops"
    candidate_metrics: list[str] = field(default_factory=lambda: ["hops", "latency"])
    max_extra_hops: int = 3
    use_cache: bool = True

    def validate(self) -> None:
        if self.k_paths < 1:
            raise ConfigurationError("routing.k_paths must be >= 1")
        if self.initial_metric not in ROUTE_METRICS:
            raise ConfigurationError(f"routing.initial_metric must be one of {ROUTE_METRICS}")
        for m in self.candidate_metrics:
            if m not in ROUTE_METRICS:
                raise ConfigurationError(f"routing.candidate_metrics entries must be in {ROUTE_METRICS}")
        if self.max_extra_hops < 0:
            raise ConfigurationError("routing.max_extra_hops must be >= 0")


@dataclass
class PartitioningConfig:
    method: str = "communication_aware"
    assignment: dict[int, int] = field(default_factory=dict)  # explicit: logical qubit -> QPU id
    refinement_passes: int = 20
    topology_aware: bool = True

    def __post_init__(self) -> None:
        self.assignment = {int(k): int(v) for k, v in dict(self.assignment).items()}

    def validate(self) -> None:
        if self.method not in PARTITION_METHODS:
            raise ConfigurationError(f"partitioning.method must be one of {PARTITION_METHODS}")
        if self.method == "explicit" and not self.assignment:
            raise ConfigurationError("partitioning.method 'explicit' requires partitioning.assignment")
        if self.refinement_passes < 0:
            raise ConfigurationError("partitioning.refinement_passes must be >= 0")


@dataclass
class ObjectiveWeights:
    """Weights of the SCQR route objective (see ``docs/ALGORITHM.md``)."""

    congestion: float = 1.0
    latency: float = 0.25
    hops: float = 0.10
    error: float = 0.50
    time: float = 0.50

    def validate(self) -> None:
        for f in dataclasses.fields(self):
            if getattr(self, f.name) < 0:
                raise ConfigurationError(f"scqr.objective.{f.name} must be >= 0")


@dataclass
class SCQRAlgorithmConfig:
    enabled: bool = True
    selective: bool = True
    repartitioning: bool = False
    objective: ObjectiveWeights = field(default_factory=ObjectiveWeights)
    min_improvement: float = 0.01
    max_reroutes_per_op: int = 1
    max_iterations_per_window: int = 200
    capacity_policy: str = "reroute_then_defer"
    max_defer_retries: int = 10_000

    def __post_init__(self) -> None:
        if isinstance(self.objective, Mapping):
            self.objective = _build_dataclass(ObjectiveWeights, self.objective, "scqr.objective")

    @property
    def policy_name(self) -> str:
        if not self.enabled:
            return "static"
        return "scqr" if self.selective else "global"

    def validate(self) -> None:
        self.objective.validate()
        if self.min_improvement < 0:
            raise ConfigurationError("scqr.min_improvement must be >= 0")
        if self.max_reroutes_per_op < 1:
            raise ConfigurationError("scqr.max_reroutes_per_op must be >= 1")
        if self.max_iterations_per_window < 1:
            raise ConfigurationError("scqr.max_iterations_per_window must be >= 1")
        if self.capacity_policy not in CAPACITY_POLICIES:
            raise ConfigurationError(f"scqr.capacity_policy must be one of {CAPACITY_POLICIES}")
        if self.max_defer_retries < 1:
            raise ConfigurationError("scqr.max_defer_retries must be >= 1")


@dataclass
class RepartitionConfig:
    persistence_windows: int = 2     # consecutive congested windows before a resource is a "region"
    max_moves_per_event: int = 1
    candidate_limit: int = 8
    min_gain: float = 0.5            # required net gain (cost units) for a move
    move_cost_weight: float = 1.0    # weight of the teleportation cost of a move
    lookahead_operations: int | None = None  # None -> all remaining operations

    def validate(self) -> None:
        if self.persistence_windows < 1:
            raise ConfigurationError("repartition.persistence_windows must be >= 1")
        if self.max_moves_per_event < 1:
            raise ConfigurationError("repartition.max_moves_per_event must be >= 1")
        if self.candidate_limit < 1:
            raise ConfigurationError("repartition.candidate_limit must be >= 1")
        if self.move_cost_weight < 0:
            raise ConfigurationError("repartition.move_cost_weight must be >= 0")


@dataclass
class ValidationConfig:
    qiskit_shots: int = 4096
    max_qubits: int = 32
    tvd_tolerance: float = 0.06
    # Aer method for the routed dynamic circuit. Matrix-product-state handles the many
    # mid-circuit measurements of the teleportation protocols far faster than shot-by-shot
    # statevector simulation; Aer's default MPS truncation threshold (1e-16) keeps it effectively exact.
    simulator_method: str = "matrix_product_state"
    # auto: simulate the whole routed circuit when it is small enough (and finishes within timeout_s),
    # otherwise fall back to compositional validation (verified gadgets + plan structure), which scales
    strategy: str = "auto"
    simulate_max_qubits: int = 16
    timeout_s: float = 20.0

    def validate(self) -> None:
        if self.qiskit_shots < 1:
            raise ConfigurationError("validation.qiskit_shots must be >= 1")
        if self.max_qubits < 1:
            raise ConfigurationError("validation.max_qubits must be >= 1")
        if not 0 < self.tvd_tolerance < 1:
            raise ConfigurationError("validation.tvd_tolerance must lie in (0, 1)")
        if self.strategy not in ("auto", "simulation", "compositional"):
            raise ConfigurationError("validation.strategy must be auto, simulation or compositional")
        if self.simulate_max_qubits < 1 or self.timeout_s <= 0:
            raise ConfigurationError("validation.simulate_max_qubits must be >= 1 and timeout_s > 0")
        if self.simulator_method not in ("matrix_product_state", "statevector", "automatic"):
            raise ConfigurationError("validation.simulator_method must be matrix_product_state, statevector "
                                     "or automatic")


@dataclass
class NetworkSimulationConfig:
    """Discrete-event network simulation of the final execution plan.

    ``backend``: ``sequence`` (SeQUeNCe, open source, PyPI), ``netsquid`` (requires
    registration at netsquid.org) or ``auto`` (NetSquid if installed, else SeQUeNCe).
    """

    backend: str = "auto"
    formalism: str = "density_matrix"          # density_matrix | ket_vector
    memory_coherence_time: float | None = None  # optional depolarizing memory decoherence (time units)
    required: bool = False                     # full mode: fail instead of skipping if no backend is installed

    def validate(self) -> None:
        if self.backend not in NETWORK_BACKENDS:
            raise ConfigurationError(f"network_simulation.backend must be one of {NETWORK_BACKENDS}")
        if self.formalism not in ("density_matrix", "ket_vector"):
            raise ConfigurationError("network_simulation.formalism must be density_matrix or ket_vector")
        if self.memory_coherence_time is not None and self.memory_coherence_time <= 0:
            raise ConfigurationError("network_simulation.memory_coherence_time must be positive when set")


@dataclass
class RandomFailuresConfig:
    rate: float = 0.0            # failures per link per time unit (Poisson); 0 disables
    mean_downtime: float = 200.0
    horizon: float = 100_000.0   # failures are generated in [0, horizon)

    def validate(self) -> None:
        if self.rate < 0 or self.mean_downtime <= 0 or self.horizon <= 0:
            raise ConfigurationError("dynamics.random_failures: rate >= 0, mean_downtime > 0, horizon > 0")


@dataclass
class DynamicsConfig:
    """Time-varying network: explicit link events and random failures (see docs/CONFIGURATION.md)."""

    events: list[dict[str, Any]] = field(default_factory=list)  # {time, link: [a, b], type, value?}
    random_failures: RandomFailuresConfig = field(default_factory=RandomFailuresConfig)

    def __post_init__(self) -> None:
        if isinstance(self.random_failures, Mapping):
            self.random_failures = _build_dataclass(RandomFailuresConfig, self.random_failures,
                                                    "dynamics.random_failures")

    def validate(self) -> None:
        self.random_failures.validate()
        for e in self.events:
            if not isinstance(e, Mapping) or not {"time", "link", "type"} <= set(e):
                raise ConfigurationError(f"dynamics.events entries need time, link and type: {e!r}")
            if set(e) - {"time", "link", "type", "value"}:
                raise ConfigurationError(f"dynamics.events entry has unknown keys: {e!r}")
            if e["type"] not in ("down", "up", "capacity", "latency"):
                raise ConfigurationError(f"dynamics event type must be down, up, capacity or latency: {e!r}")


@dataclass
class RuntimeConfig:
    """Discrete-event execution with runtime adaptivity (mode ``runtime_simulation``)."""

    epr_success_probability: float = 1.0  # per attempt; attempts last epr_generation * p (same mean time)
    policy: str | None = None             # static | global | scqr; None -> the planning policy
    reroute_in_flight: bool = True        # abort + reroute operations whose pending hops lose a link
    # when SCQR reconsiders a route at admission: "blocked" - only if the planned route cannot be admitted
    # now (the plan already accounted for expected congestion); "congestion" - also when live utilization
    # would reach the congestion trigger
    reroute_trigger: str = "blocked"
    max_attempts: int = 1_000_000         # safety bound on generation attempts per hop

    def validate(self) -> None:
        if not 0 < self.epr_success_probability <= 1:
            raise ConfigurationError("runtime.epr_success_probability must lie in (0, 1]")
        if self.policy is not None and self.policy not in ("static", "global", "scqr"):
            raise ConfigurationError("runtime.policy must be static, global, scqr or null")
        if self.max_attempts < 1:
            raise ConfigurationError("runtime.max_attempts must be >= 1")
        if self.reroute_trigger not in ("blocked", "congestion"):
            raise ConfigurationError("runtime.reroute_trigger must be blocked or congestion")


@dataclass
class OutputConfig:
    results_dir: str = "results"
    save_figures: bool = False
    log_level: str = "INFO"

    def validate(self) -> None:
        if self.log_level.upper() not in ("DEBUG", "INFO", "WARNING", "ERROR"):
            raise ConfigurationError("output.log_level must be DEBUG, INFO, WARNING or ERROR")


@dataclass
class SCQRConfig:
    """Root configuration object."""

    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    qpus: QPUConfig = field(default_factory=QPUConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    timing: TimingConfig = field(default_factory=TimingConfig)
    congestion: CongestionConfig = field(default_factory=CongestionConfig)
    routing: RoutingConfig = field(default_factory=RoutingConfig)
    partitioning: PartitioningConfig = field(default_factory=PartitioningConfig)
    scqr: SCQRAlgorithmConfig = field(default_factory=SCQRAlgorithmConfig)
    repartition: RepartitionConfig = field(default_factory=RepartitionConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    network_simulation: NetworkSimulationConfig = field(default_factory=NetworkSimulationConfig)
    dynamics: DynamicsConfig = field(default_factory=DynamicsConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    source_path: str | None = field(default=None, compare=False)

    def validate(self) -> "SCQRConfig":
        for f in dataclasses.fields(self):
            section = getattr(self, f.name)
            if hasattr(section, "validate"):
                section.validate()
        return self

    # ----------------------------------------------------------------- loading
    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None, source_path: str | None = None) -> "SCQRConfig":
        data = dict(data or {})
        cfg = _build_dataclass(cls, {k: v for k, v in data.items()}, "config")
        cfg.source_path = source_path
        return cfg.validate()

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SCQRConfig":
        from scqr.paths import not_found_message, resolve
        found = resolve(path)
        if found is None:
            raise ConfigurationError(not_found_message("configuration file", path))
        path = found
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        if not isinstance(data, Mapping):
            raise ConfigurationError(f"{path}: top level must be a mapping")
        cfg = cls.from_dict(data, source_path=str(path))
        # topology files are resolved relative to the configuration file
        tf = cfg.network.topology_file
        if tf and not Path(tf).is_absolute() and not Path(tf).exists():
            candidate = path.parent / tf
            if candidate.exists():
                cfg.network.topology_file = str(candidate)
        return cfg

    def to_dict(self) -> dict[str, Any]:
        out = _to_plain(self)
        out.pop("source_path", None)
        return out

    def copy(self) -> "SCQRConfig":
        return copy.deepcopy(self)

    def with_overrides(self, overrides: Mapping[str, Any]) -> "SCQRConfig":
        """Return a validated copy with dotted-path overrides applied.

        Example: ``cfg.with_overrides({"scqr.selective": False, "qpus.count": 6})``.
        """
        data = self.to_dict()
        for dotted, value in overrides.items():
            set_dotted(data, dotted, value)
        return SCQRConfig.from_dict(data, source_path=self.source_path)


# --------------------------------------------------------------------- helpers
def set_dotted(data: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = data
    for p in parts[:-1]:
        if p not in node or not isinstance(node[p], dict):
            raise ConfigurationError(f"unknown configuration path '{dotted}'")
        node = node[p]
    if parts[-1] not in node:
        raise ConfigurationError(f"unknown configuration path '{dotted}'")
    node[parts[-1]] = value


def _build_dataclass(cls: type, data: Mapping[str, Any], where: str) -> Any:
    if not isinstance(data, Mapping):
        raise ConfigurationError(f"{where}: expected a mapping, got {type(data).__name__}")
    fields = {f.name: f for f in dataclasses.fields(cls) if f.init}
    unknown = set(data) - set(fields)
    if unknown:
        raise ConfigurationError(f"{where}: unknown key(s) {sorted(unknown)}; allowed: {sorted(fields)}")
    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        f = fields[name]
        default = _field_default(f)
        if dataclasses.is_dataclass(default) and not isinstance(default, ValueRange) and isinstance(value, Mapping):
            kwargs[name] = _build_dataclass(type(default), value, f"{where}.{name}")
        else:
            kwargs[name] = value
    try:
        return cls(**kwargs)
    except TypeError as exc:  # pragma: no cover - defensive
        raise ConfigurationError(f"{where}: {exc}") from exc


def _field_default(f: dataclasses.Field) -> Any:
    if f.default is not dataclasses.MISSING:
        return f.default
    if f.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
        return f.default_factory()  # type: ignore[misc]
    return None


def _to_plain(obj: Any) -> Any:
    if isinstance(obj, ValueRange):
        return {"min": obj.min, "max": obj.max}
    if dataclasses.is_dataclass(obj):
        return {f.name: _to_plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    return obj

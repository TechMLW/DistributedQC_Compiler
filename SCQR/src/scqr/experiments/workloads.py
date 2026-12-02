"""Workload library and registry.

Nothing in SCQR assumes a particular algorithm; these generators only provide
reproducible benchmark circuits. New workloads can be added with
:func:`register_workload` or loaded from a Python file / OpenQASM file with
:func:`load_circuit_file`.
"""

from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from qiskit import QuantumCircuit, qasm2, qasm3

from scqr.errors import CircuitParseError, NoCircuitDefinedError

WorkloadFn = Callable[..., QuantumCircuit]
_REGISTRY: dict[str, WorkloadFn] = {}


def register_workload(name: str) -> Callable[[WorkloadFn], WorkloadFn]:
    def deco(fn: WorkloadFn) -> WorkloadFn:
        if name in _REGISTRY:
            raise ValueError(f"workload '{name}' already registered")
        _REGISTRY[name] = fn
        return fn
    return deco


def available_workloads() -> list[str]:
    return sorted(_REGISTRY)


def build_workload(name: str, rng: np.random.Generator | None = None, **params: Any) -> QuantumCircuit:
    if name not in _REGISTRY:
        raise CircuitParseError(f"unknown workload '{name}'; available: {available_workloads()}")
    return _REGISTRY[name](rng=rng if rng is not None else np.random.default_rng(0), **params)


# --------------------------------------------------------------------------- generators
@register_workload("bell")
def bell(rng=None, measure: bool = True) -> QuantumCircuit:
    qc = QuantumCircuit(2, name="bell")
    qc.h(0)
    qc.cx(0, 1)
    if measure:
        qc.measure_all()
    return qc


@register_workload("ghz")
def ghz(num_qubits: int = 8, rng=None, measure: bool = True) -> QuantumCircuit:
    qc = QuantumCircuit(num_qubits, name=f"ghz{num_qubits}")
    qc.h(0)
    for i in range(num_qubits - 1):
        qc.cx(i, i + 1)
    if measure:
        qc.measure_all()
    return qc


@register_workload("teleportation")
def teleportation(theta: float = 0.7, phi: float = 0.3, rng=None) -> QuantumCircuit:
    """Teleport RY(theta)RZ(phi)|0> from q0 to q2 using *deferred measurement*.

    Classical feed-forward is replaced by quantum-controlled corrections (CX, CZ)
    so the workload stays a static circuit, as SCQR's operation model requires.
    """
    qc = QuantumCircuit(3, 1, name="teleportation")
    qc.ry(theta, 0)
    qc.rz(phi, 0)
    qc.h(1)
    qc.cx(1, 2)
    qc.cx(0, 1)
    qc.h(0)
    qc.cx(1, 2)   # deferred X correction
    qc.cz(0, 2)   # deferred Z correction
    qc.rz(-phi, 2)  # undo the preparation so the ideal outcome is deterministic |0>
    qc.ry(-theta, 2)
    qc.measure(2, 0)
    return qc


@register_workload("dynamic_teleportation")
def dynamic_teleportation(theta: float = 0.7, phi: float = 0.3, rng=None) -> QuantumCircuit:
    """Teleportation with real mid-circuit measurement and classical feed-forward (dynamic circuit).

    The ideal outcome of the final measurement is deterministic ``0``.
    """
    from qiskit import ClassicalRegister, QuantumRegister
    q = QuantumRegister(3, "q")
    m = ClassicalRegister(2, "m")
    out = ClassicalRegister(1, "out")
    qc = QuantumCircuit(q, m, out, name="dynamic_teleportation")
    qc.ry(theta, 0)
    qc.rz(phi, 0)
    qc.h(1)
    qc.cx(1, 2)
    qc.cx(0, 1)
    qc.h(0)
    qc.measure(0, m[0])
    qc.measure(1, m[1])
    with qc.if_test((m[1], 1)):
        qc.x(2)
    with qc.if_test((m[0], 1)):
        qc.z(2)
    qc.rz(-phi, 2)
    qc.ry(-theta, 2)
    qc.measure(2, out[0])
    return qc


@register_workload("dynamic_ghz")
def dynamic_ghz(num_qubits: int = 7, rng=None, measure: bool = True) -> QuantumCircuit:
    """Constant-depth GHZ preparation with measurement and feed-forward.

    Data qubits sit on even indices, ancillas on odd ones: Bell pairs between
    neighbours are fused by measuring parity ancillas; X corrections are applied
    with ``if_test`` on the XOR (parity) of preceding ancilla outcomes.
    """
    from qiskit import ClassicalRegister
    if num_qubits < 3 or num_qubits % 2 == 0:
        raise CircuitParseError("dynamic_ghz needs an odd number of qubits >= 3")
    data = list(range(0, num_qubits, 2))
    anc = list(range(1, num_qubits, 2))
    par = ClassicalRegister(len(anc), "par")
    qc = QuantumCircuit(num_qubits, name=f"dynamic_ghz{len(data)}")
    qc.add_register(par)
    for d in data:
        qc.h(d)
    for i, a in enumerate(anc):          # ancilla a measures the parity of data[i], data[i+1]
        qc.cx(data[i], a)
        qc.cx(data[i + 1], a)
        qc.measure(a, par[i])
    from qiskit.circuit.classical import expr as _expr
    for j in range(1, len(data)):        # flip data[j] if the cumulative parity is odd
        parity = _expr.lift(par[0])
        for i in range(1, j):
            parity = _expr.bit_xor(parity, par[i])
        with qc.if_test(parity):
            qc.x(data[j])
    if measure:
        final = ClassicalRegister(len(data), "ghz")
        qc.add_register(final)
        for k, d in enumerate(data):
            qc.measure(d, final[k])
    return qc


@register_workload("qft")
def qft(num_qubits: int = 6, rng=None, measure: bool = True) -> QuantumCircuit:
    from qiskit.circuit.library import QFTGate
    qc = QuantumCircuit(num_qubits, name=f"qft{num_qubits}")
    for i in range(num_qubits):
        if i % 2 == 0:
            qc.x(i)
        else:
            qc.h(i)
    qc.append(QFTGate(num_qubits), range(num_qubits))  # decomposed by the SCQR parser
    if measure:
        qc.measure_all()
    return qc


@register_workload("adder")
def ripple_adder(bits: int = 3, a: int = 5, b: int = 3, rng=None) -> QuantumCircuit:
    """Cuccaro ripple-carry adder computing ``b <- a + b`` (Toffolis are decomposed by the parser)."""
    n = 2 * bits + 2
    qc = QuantumCircuit(n, bits + 1, name=f"adder{bits}")
    cin, a_reg, b_reg, cout = 0, list(range(1, 1 + bits)), list(range(1 + bits, 1 + 2 * bits)), n - 1
    for i in range(bits):
        if (a >> i) & 1:
            qc.x(a_reg[i])
        if (b >> i) & 1:
            qc.x(b_reg[i])

    def maj(c, bq, aq):
        qc.cx(aq, bq)
        qc.cx(aq, c)
        qc.ccx(c, bq, aq)

    def uma(c, bq, aq):
        qc.ccx(c, bq, aq)
        qc.cx(aq, c)
        qc.cx(c, bq)

    maj(cin, b_reg[0], a_reg[0])
    for i in range(1, bits):
        maj(a_reg[i - 1], b_reg[i], a_reg[i])
    qc.cx(a_reg[-1], cout)
    for i in reversed(range(1, bits)):
        uma(a_reg[i - 1], b_reg[i], a_reg[i])
    uma(cin, b_reg[0], a_reg[0])
    for i in range(bits):
        qc.measure(b_reg[i], i)
    qc.measure(cout, bits)
    return qc


@register_workload("qaoa")
def qaoa_maxcut(num_qubits: int = 8, layers: int = 1, edge_probability: float = 0.5,
                rng: np.random.Generator | None = None, measure: bool = True) -> QuantumCircuit:
    rng = rng if rng is not None else np.random.default_rng(0)
    edges = [(i, j) for i in range(num_qubits) for j in range(i + 1, num_qubits) if rng.random() < edge_probability]
    qc = QuantumCircuit(num_qubits, name=f"qaoa{num_qubits}")
    qc.h(range(num_qubits))
    for _ in range(layers):
        gamma, beta = float(rng.uniform(0, math.pi)), float(rng.uniform(0, math.pi))
        for i, j in edges:
            qc.cx(i, j)
            qc.rz(2 * gamma, j)
            qc.cx(i, j)
        for q in range(num_qubits):
            qc.rx(2 * beta, q)
    if measure:
        qc.measure_all()
    return qc


@register_workload("variational")
def hardware_efficient_ansatz(num_qubits: int = 8, layers: int = 2, rng: np.random.Generator | None = None,
                              measure: bool = True) -> QuantumCircuit:
    rng = rng if rng is not None else np.random.default_rng(0)
    qc = QuantumCircuit(num_qubits, name=f"hea{num_qubits}x{layers}")
    for _ in range(layers):
        for q in range(num_qubits):
            qc.ry(float(rng.uniform(0, 2 * math.pi)), q)
            qc.rz(float(rng.uniform(0, 2 * math.pi)), q)
        for q in range(0, num_qubits - 1, 2):
            qc.cz(q, q + 1)
        for q in range(1, num_qubits - 1, 2):
            qc.cx(q, q + 1)
    if measure:
        qc.measure_all()
    return qc


_ONE_Q = ("x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "sxdg")
_ROT = ("rx", "ry", "rz")
_TWO_Q = ("cx", "cz", "swap", "ecr")


@register_workload("random")
def random_circuit(num_qubits: int = 8, num_gates: int = 60, two_qubit_fraction: float = 0.4,
                   two_qubit_gates: tuple[str, ...] = ("cx", "cz"), rng: np.random.Generator | None = None,
                   measure: bool = True) -> QuantumCircuit:
    rng = rng if rng is not None else np.random.default_rng(0)
    qc = QuantumCircuit(num_qubits, name=f"random{num_qubits}x{num_gates}")
    for _ in range(num_gates):
        if num_qubits > 1 and rng.random() < two_qubit_fraction:
            a, b = (int(x) for x in rng.choice(num_qubits, 2, replace=False))
            getattr(qc, str(rng.choice(list(two_qubit_gates))))(a, b)
        elif rng.random() < 0.5:
            getattr(qc, str(rng.choice(_ROT)))(float(rng.uniform(0, 2 * math.pi)), int(rng.integers(num_qubits)))
        else:
            getattr(qc, str(rng.choice(_ONE_Q)))(int(rng.integers(num_qubits)))
    if measure:
        qc.measure_all()
    return qc


@register_workload("communication_pairs")
def communication_pairs(num_qubits: int = 16, num_pairs: int = 50, single_qubit_density: float = 0.5,
                        layer_width: int | None = None, rng: np.random.Generator | None = None,
                        measure: bool = True) -> QuantumCircuit:
    """Benchmark of ``num_pairs`` two-qubit interactions between random qubit pairs.

    Pairs are grouped into layers of up to ``layer_width`` disjoint pairs (default
    ``num_qubits // 2``) so that many interactions are concurrently pending - the
    regime in which network congestion arises. Each qubit receives a random
    rotation with probability ``single_qubit_density`` before each layer.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    if num_qubits < 2:
        raise CircuitParseError("communication_pairs needs at least 2 qubits")
    width = layer_width or num_qubits // 2
    qc = QuantumCircuit(num_qubits, name=f"pairs{num_pairs}")
    placed = 0
    while placed < num_pairs:
        for q in range(num_qubits):
            if rng.random() < single_qubit_density:
                getattr(qc, str(rng.choice(_ROT)))(float(rng.uniform(0, 2 * math.pi)), q)
        perm = [int(x) for x in rng.permutation(num_qubits)]
        for k in range(min(width, num_qubits // 2, num_pairs - placed)):
            qc.cx(perm[2 * k], perm[2 * k + 1])
            placed += 1
    if measure:
        qc.measure_all()
    return qc


@register_workload("custom")
def custom_circuit(num_qubits: int = 12, two_qubit_gates: int = 40, single_qubit_density: float = 0.3,
                   pattern: str = "random", clusters: int = 3, cross_fraction: float = 0.2, hubs: int = 1,
                   parallel: bool = True, gates: str = "cx", conditional_fraction: float = 0.0,
                   rng: np.random.Generator | None = None, measure: bool = True) -> QuantumCircuit:
    """A circuit with chosen *properties* (for studying how circuit structure affects congestion).

    pattern - which qubit pairs interact:
      ``random``      uniformly random pairs
      ``nearest``     neighbours on a ring (i, i+1): little cross-QPU traffic after good placement
      ``all_to_all``  cycles through every pair
      ``clustered``   ``clusters`` groups; a gate crosses groups with probability ``cross_fraction``
      ``hub``         ``hubs`` hot-spot qubits take part in every gate (star-shaped traffic)
      ``bipartite``   first half x second half only (maximal cross traffic)
    parallel   - True: gates are packed into layers of disjoint pairs (many concurrent remote gates ->
                 congestion); False: one two-qubit gate per layer (low concurrency)
    gates      - comma-separated two-qubit gate types drawn uniformly: any of cx, cz, swap, ecr
    conditional_fraction - fraction of two-qubit gates preceded by a mid-circuit measurement of a random
                 other qubit and a classically conditioned X (feed-forward across QPUs; dynamic circuit)
    """
    from qiskit import ClassicalRegister
    rng = rng if rng is not None else np.random.default_rng(0)
    n = int(num_qubits)
    if n < 2:
        raise CircuitParseError("custom circuit needs at least 2 qubits")
    kinds = [g.strip().lower() for g in str(gates).split(",") if g.strip()]
    if not kinds or set(kinds) - {"cx", "cz", "swap", "ecr"}:
        raise CircuitParseError("gates must be a comma-separated subset of cx, cz, swap, ecr")
    if pattern not in ("random", "nearest", "all_to_all", "clustered", "hub", "bipartite"):
        raise CircuitParseError(f"unknown pattern {pattern!r}")
    if not 0.0 <= conditional_fraction <= 1.0 or not 0.0 <= cross_fraction <= 1.0:
        raise CircuitParseError("conditional_fraction and cross_fraction must lie in [0, 1]")
    if conditional_fraction > 0 and n < 3:
        raise CircuitParseError("conditional gates need at least 3 qubits (a third qubit is measured)")
    groups = np.array_split(np.arange(n), max(1, min(int(clusters), n)))
    group_of = {int(q): g for g, members in enumerate(groups) for q in members}
    all_pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
    hub_set = list(range(max(1, min(int(hubs), n - 1))))

    a2a_next = [0]   # all_to_all: position in the cyclic list of every pair

    def draw_pair(k: int, busy: set[int] = frozenset()) -> tuple[int, int]:
        if pattern == "nearest":
            a = int(rng.integers(n))
            return a, (a + 1) % n
        if pattern == "all_to_all":
            # next pair in cyclic order that fits the current layer (keeps parallel layers dense)
            for off in range(len(all_pairs)):
                pair = all_pairs[(a2a_next[0] + off) % len(all_pairs)]
                if pair[0] not in busy and pair[1] not in busy:
                    a2a_next[0] = (a2a_next[0] + off + 1) % len(all_pairs)
                    return pair
            return all_pairs[a2a_next[0]]
        if pattern == "hub":
            h = int(rng.choice(hub_set))
            other = int(rng.choice([q for q in range(n) if q != h]))
            return h, other
        if pattern == "bipartite":
            half = n // 2
            return int(rng.integers(half)), int(half + rng.integers(n - half))
        if pattern == "clustered" and len(groups) > 1:
            a = int(rng.integers(n))
            if rng.random() < cross_fraction:
                pool = [q for q in range(n) if group_of[q] != group_of[a]]
            else:
                pool = [q for q in groups[group_of[a]] if q != a]
            if pool:
                return a, int(rng.choice(pool))
        a, b = rng.choice(n, 2, replace=False)
        return int(a), int(b)

    n_cond = int(round(conditional_fraction * two_qubit_gates))
    cond_at = set(int(x) for x in rng.choice(two_qubit_gates, n_cond, replace=False)) if n_cond else set()
    qc = QuantumCircuit(n, name=f"custom_{pattern}_{n}q")
    mid = ClassicalRegister(len(cond_at), "mid") if cond_at else None
    if mid is not None:
        qc.add_register(mid)
    m_idx, placed, k = 0, 0, 0
    while placed < two_qubit_gates:
        for q in range(n):                      # single-qubit layer
            if rng.random() < single_qubit_density:
                getattr(qc, str(rng.choice(_ROT)))(float(rng.uniform(0, 2 * math.pi)), q)
        busy: set[int] = set()
        width = max(1, n // 2) if parallel else 1
        attempts = 0
        layer_gates = 0
        while layer_gates < width and placed < two_qubit_gates and attempts < 20 * n:
            attempts += 1
            a, b = draw_pair(k, busy if parallel else set())
            if a == b or (parallel and (a in busy or b in busy)):
                continue
            if placed in cond_at:               # mid-circuit measurement + feed-forward
                others = [q for q in range(n) if q not in (a, b) and q not in busy] or \
                    [q for q in range(n) if q not in (a, b)]   # fallback: only adds a dependency
                probe = int(rng.choice(others))
                qc.h(probe)
                qc.measure(probe, mid[m_idx])
                with qc.if_test((mid[m_idx], 1)):
                    qc.x(a)
                m_idx += 1
                busy.add(probe)
            getattr(qc, str(rng.choice(kinds)))(a, b)
            busy.update((a, b))
            placed += 1
            layer_gates += 1
            k += 1
        if layer_gates == 0:                    # pattern cannot fill a layer (e.g. hub); place one anyway
            a, b = draw_pair(k)
            getattr(qc, str(rng.choice(kinds)))(a, b)
            placed += 1
            k += 1
    if measure:
        qc.measure_all()
    return qc


# --------------------------------------------------------------------------- files
def loads_qasm(text: str) -> QuantumCircuit:
    """Parse OpenQASM 2 or 3 text.

    OpenQASM 2 is read with Qiskit's extended standard gate set (``sx``, ``sxdg``, ``rzz``, ...), which
    ``qasm2.dumps`` emits but the strict ``qelib1.inc`` does not define.
    """
    if "OPENQASM 3" in text:
        return qasm3.loads(text)
    return qasm2.loads(text, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)


CIRCUIT_SUFFIXES = (".py", ".qasm", ".qasm2", ".qasm3", ".qpy")


@dataclass
class NamedCircuit:
    """A workload together with a human-readable name (file stem, or ``file:key`` for multi-circuit files)."""

    name: str
    workload: QuantumCircuit | list
    source: str = ""


def _is_operation_list(obj: Any) -> bool:
    return isinstance(obj, list) and bool(obj) and not any(isinstance(x, QuantumCircuit) for x in obj)


def _import_module(path: Path):
    spec = importlib.util.spec_from_file_location(f"scqr_user_circuit_{path.stem}_{abs(hash(path))}", path)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise CircuitParseError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _collect(obj: Any, stem: str, path: Path) -> list[NamedCircuit]:
    """Normalise what a module defines into named circuits."""
    if isinstance(obj, QuantumCircuit) or _is_operation_list(obj):
        return [NamedCircuit(stem, obj, str(path))]
    if isinstance(obj, dict):
        items = list(obj.items())
    elif isinstance(obj, (list, tuple)):
        items = [(getattr(c, "name", None) or str(i), c) for i, c in enumerate(obj)]
    else:
        raise CircuitParseError(f"{path}: expected QuantumCircuit(s) or operation list(s), got {type(obj).__name__}")
    out = []
    for key, c in items:
        if not (isinstance(c, QuantumCircuit) or _is_operation_list(c)):
            raise CircuitParseError(f"{path}: entry {key!r} is not a QuantumCircuit or operation list")
        out.append(NamedCircuit(f"{stem}:{key}", c, str(path)))
    if not out:
        raise CircuitParseError(f"{path}: defines an empty circuit collection")
    return out


def load_circuits_from_file(path: str | Path) -> list[NamedCircuit]:
    """All circuits defined by one file.

    ``.qasm`` - one circuit. ``.py`` - the first of ``build_circuits()``, ``circuits``,
    ``build_circuit()``, ``circuit`` that exists; the plural forms may return a list or a
    ``{name: circuit}`` dict.
    """
    from scqr.paths import not_found_message, resolve
    found = resolve(path)
    if found is None:
        raise CircuitParseError(not_found_message("circuit file", path))
    path = found
    if path.suffix in (".qasm", ".qasm2", ".qasm3"):
        text = path.read_text(encoding="utf-8")
        try:
            qc = loads_qasm(text)
        except Exception as exc:
            raise CircuitParseError(f"{path}: cannot load OpenQASM: {type(exc).__name__}: {exc}") from exc
        qc.name = path.stem
        return [NamedCircuit(path.stem, qc, str(path))]
    if path.suffix == ".qpy":   # Qiskit's lossless binary format (may hold several circuits)
        from qiskit import qpy
        try:
            with path.open("rb") as fh:
                loaded = qpy.load(fh)
        except Exception as exc:
            raise CircuitParseError(f"{path}: cannot load QPY: {type(exc).__name__}: {exc}") from exc
        if len(loaded) == 1:
            return [NamedCircuit(path.stem, loaded[0], str(path))]
        return [NamedCircuit(f"{path.stem}:{c.name or i}", c, str(path)) for i, c in enumerate(loaded)]
    if path.suffix != ".py":
        raise CircuitParseError(f"unsupported circuit file type '{path.suffix}' (use .py, .qasm or .qpy)")
    try:
        module = _import_module(path)
        for attr, call in (("build_circuits", True), ("circuits", False), ("build_circuit", True),
                           ("circuit", False)):
            if hasattr(module, attr):
                obj = getattr(module, attr)
                return _collect(obj() if call else obj, path.stem, path)
    except CircuitParseError:
        raise
    except Exception as exc:
        raise CircuitParseError(f"{path}: error while building its circuit(s): {type(exc).__name__}: {exc}") from exc
    raise NoCircuitDefinedError(f"{path} must define build_circuits(), circuits, build_circuit() or circuit")


def load_circuit_file(path: str | Path) -> QuantumCircuit:
    """Load exactly one circuit (error if the file defines several)."""
    items = load_circuits_from_file(path)
    if len(items) != 1:
        raise CircuitParseError(f"{path} defines {len(items)} circuits ({[c.name for c in items]}); "
                                "use load_circuits() / pass it to a multi-circuit command")
    return items[0].workload


def load_circuits(paths: str | Path | list[str | Path], recursive: bool = False,
                  skip_invalid: bool = False) -> list[NamedCircuit]:
    """Circuits from files, directories (all ``.py`` / ``.qasm`` files) and glob patterns.

    Explicitly named files must load. Python files found while scanning a directory or a
    glob that define no circuit at all (driver scripts) are skipped; files that fail to load
    raise, unless ``skip_invalid`` is set.
    """
    import glob as _glob
    from scqr.paths import PROJECT_ROOT, not_found_message, resolve
    if isinstance(paths, (str, Path)):
        paths = [paths]
    out: list[NamedCircuit] = []
    seen: set[str] = set()
    for raw in paths:
        raw_s = str(raw)
        if any(ch in raw_s for ch in "*?["):
            matches = sorted(_glob.glob(raw_s, recursive=True)) or sorted(
                _glob.glob(str(PROJECT_ROOT / raw_s), recursive=True))
            files, scanned = [Path(m) for m in matches if Path(m).suffix in CIRCUIT_SUFFIXES], True
            if not files:
                raise CircuitParseError(f"no circuit files match {raw_s}")
        else:
            found = resolve(raw)
            if found is None:
                raise CircuitParseError(not_found_message("circuit path", raw))
            if found.is_dir():
                pattern = "**/*" if recursive else "*"
                files = sorted(p for p in found.glob(pattern) if p.suffix in CIRCUIT_SUFFIXES and p.is_file())
                scanned = True
                if not files:
                    raise CircuitParseError(f"directory {found} contains no .py / .qasm circuit files")
            else:
                files, scanned = [found], False
        for f in files:
            key = str(f.resolve())
            if key in seen:
                continue
            seen.add(key)
            try:
                out.extend(load_circuits_from_file(f))
            except NoCircuitDefinedError:
                if scanned or skip_invalid:   # driver scripts in a scanned folder are not circuits
                    continue
                raise
            except CircuitParseError:
                if skip_invalid:
                    continue
                raise
    if not out:
        raise CircuitParseError(f"no circuits found in {list(map(str, paths))}")
    names: dict[str, int] = {}
    for c in out:  # make names unique
        if c.name in names:
            names[c.name] += 1
            c.name = f"{c.name}#{names[c.name]}"
        else:
            names[c.name] = 0
    return out

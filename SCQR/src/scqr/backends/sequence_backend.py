"""SeQUeNCe kernel for the network-simulation backend.

SeQUeNCe (Simulator of QUantum Network Communication, Argonne National
Laboratory; ``pip install sequence``) is an open-source discrete-event
quantum-network simulator. Used here:

* ``sequence.kernel.timeline.Timeline`` - discrete-event engine (integer ps clock),
  with its density-matrix (or ket) quantum manager for the EPR states;
* ``sequence.topology.node.Node`` - one node per QPU;
* ``sequence.components.optical_channel.QuantumChannel`` - one lossless channel
  per link direction, delay = link latency (photons carry quantum-manager keys);
* ``sequence.components.optical_channel.ClassicalChannel`` - one per link
  direction, delay = link latency;
* ``sequence.protocol.Protocol`` / ``sequence.message.Message`` - message delivery;
* ``sequence.components.circuit.Circuit`` - Bell measurements and Pauli corrections.

SCQR time units are interpreted as nanoseconds; SeQUeNCe runs in picoseconds.
"""

from __future__ import annotations

import importlib.util
from enum import Enum
from typing import Any, Callable

import numpy as np

from scqr.backends.network_sim import SimulationKernel
from scqr.errors import BackendUnavailableError
from scqr.hardware.topology import NetworkTopology

PS_PER_UNIT = 1000  # 1 SCQR time unit = 1 ns = 1000 ps
_PHI_PLUS = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
_PAULI = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


def sequence_available() -> bool:
    return importlib.util.find_spec("sequence") is not None


def werner_state(fidelity: float) -> np.ndarray:
    proj = np.outer(_PHI_PLUS, _PHI_PLUS.conj())
    return fidelity * proj + (1 - fidelity) / 3 * (np.eye(4) - proj)


def _embed(op: np.ndarray, index: int, n: int) -> np.ndarray:
    """Single-qubit operator acting on qubit ``index`` of ``n`` (qubit 0 = most significant)."""
    out = np.array([[1]], dtype=complex)
    for i in range(n):
        out = np.kron(out, op if i == index else np.eye(2))
    return out


def reduced_density(rho: np.ndarray, keys: list[int], keep: list[int]) -> np.ndarray:
    """Partial trace keeping ``keep`` (in that order)."""
    n = len(keys)
    t = rho.reshape([2] * (2 * n))
    keep_idx = [keys.index(k) for k in keep]
    trace_idx = [i for i in range(n) if i not in keep_idx]
    # trace out from the highest index down so remaining axis positions stay valid
    for i in sorted(trace_idx, reverse=True):
        m = t.ndim // 2
        t = np.trace(t, axis1=i, axis2=i + m)
    remaining = [i for i in range(n) if i not in trace_idx]  # current axis order
    m = len(remaining)
    perm = [remaining.index(i) for i in keep_idx]
    t = np.transpose(t, perm + [p + m for p in perm])
    d = 2 ** m
    return t.reshape(d, d)


class _MsgType(Enum):
    SCQR = "scqr"


class SequenceKernel(SimulationKernel):
    name = "sequence"
    time_resolution = 1.0 / PS_PER_UNIT  # integer picosecond clock

    def __init__(self) -> None:
        if not sequence_available():
            raise BackendUnavailableError("SeQUeNCe is not installed (pip install sequence)")
        self.tl = None
        self._prev_formalism: str | None = None

    # ------------------------------------------------------------------ setup
    def setup(self, topology: NetworkTopology, seed: int, formalism: str) -> None:
        from sequence.components.optical_channel import ClassicalChannel, QuantumChannel
        from sequence.kernel.quantum_manager import QuantumManager
        from sequence.kernel.timeline import Timeline
        from sequence.protocol import Protocol
        from sequence.topology.node import Node

        kernel = self
        self._prev_formalism = QuantumManager.get_active_formalism()  # SeQUeNCe keeps this globally
        self.tl = Timeline(formalism=formalism)
        self.formalism = formalism
        self.rng = np.random.default_rng(seed)
        self._qcb: dict[str, Callable[[Any], None]] = {}
        self._counter = 0

        class _Inbox(Protocol):
            def received_message(self, src: str, msg) -> bool:
                cb, payload = msg.payload
                cb(payload)
                return True

        class _QPUNode(Node):
            def receive_qubit(self, src: str, qubit) -> None:  # noqa: D401 - SeQUeNCe hook
                key = qubit.quantum_state
                # the photon is absorbed into the node's communication memory: detach it so that
                # Photon.__del__ does not delete the (now stored) quantum state from the manager
                qubit.timeline = None
                kernel._qcb.pop(qubit.name)(key)

        self.nodes: dict[int, Node] = {}
        for qid in sorted(topology.qpus):
            node = _QPUNode(f"QPU{qid}", self.tl, seed=int(self.rng.integers(2 ** 31)))
            node.protocols.append(_Inbox(node, "scqr_inbox"))
            self.nodes[qid] = node
        for (a, b), link in sorted(topology.links.items()):
            delay_ps = int(round(link.latency * PS_PER_UNIT))
            for s, d in ((a, b), (b, a)):
                qc = QuantumChannel(f"qc_{s}_{d}", self.tl, attenuation=0.0, distance=0.0)
                qc.light_speed = 1.0
                qc.distance = float(delay_ps)  # delay = distance / light_speed = latency (ps)
                qc.set_ends(self.nodes[s], self.nodes[d].name)
                cc = ClassicalChannel(f"cc_{s}_{d}", self.tl, distance=0.0, delay=max(delay_ps, 0))
                cc.delay = delay_ps
                cc.set_ends(self.nodes[s], self.nodes[d].name)
        self.tl.init()
        for (a, b), link in topology.links.items():
            for s, d in ((a, b), (b, a)):
                qc = self.tl.get_entity_by_name(f"qc_{s}_{d}")
                if qc.delay != int(round(link.latency * PS_PER_UNIT)) or qc.loss != 0:
                    raise BackendUnavailableError(f"unexpected SeQUeNCe channel setup for {s}->{d}")

    def teardown(self) -> None:
        if self._prev_formalism is not None:
            from sequence.kernel.quantum_manager import QuantumManager
            QuantumManager.set_global_manager_formalism(self._prev_formalism)
            self._prev_formalism = None

    # ----------------------------------------------------------------- events
    def now(self) -> float:
        return self.tl.now() / PS_PER_UNIT

    def _priority(self) -> int:
        self._counter += 1
        return self._counter  # FIFO among simultaneous events (deterministic)

    def call_after(self, delay: float, fn: Callable[..., None], *args: Any) -> None:
        from sequence.kernel.event import Event
        from sequence.kernel.process import Process
        t = self.tl.now() + int(round(delay * PS_PER_UNIT))
        self.tl.schedule(Event(t, Process(self, "_dispatch", [fn, args]), self._priority()))

    @staticmethod
    def _dispatch(fn: Callable[..., None], args: tuple) -> None:
        fn(*args)

    def send_classical(self, src: int, dst: int, payload: Any, on_receive: Callable[[Any], None]) -> None:
        from sequence.message import Message
        msg = Message(_MsgType.SCQR, "scqr_inbox")
        msg.payload = (on_receive, payload)
        self.nodes[src].send_message(self.nodes[dst].name, msg, priority=self._priority())

    def send_qubit(self, src: int, dst: int, qubit: Any, on_receive: Callable[[Any], None]) -> None:
        from sequence.components.photon import Photon
        from sequence.utils.encoding import single_atom
        self._counter += 1
        name = f"photon{self._counter}"
        self._qcb[name] = on_receive
        photon = Photon(name, self.tl, encoding_type=single_atom, quantum_state=int(qubit), use_qm=True)
        self.nodes[src].send_qubit(self.nodes[dst].name, photon)

    def set_link_latency(self, a: int, b: int, latency: float) -> None:
        delay_ps = int(round(latency * PS_PER_UNIT))
        for s, d in ((a, b), (b, a)):
            self.tl.get_entity_by_name(f"qc_{s}_{d}").delay = delay_ps
            self.tl.get_entity_by_name(f"cc_{s}_{d}").delay = delay_ps

    def run(self) -> None:
        self.tl.run()
        if self._qcb:
            raise BackendUnavailableError(f"{len(self._qcb)} photons were never delivered by SeQUeNCe")

    def events_processed(self) -> int:
        return int(self.tl.run_counter)

    # ---------------------------------------------------------------- quantum
    @property
    def qm(self):
        return self.tl.quantum_manager

    def new_werner_pair(self, fidelity: float) -> tuple[int, int]:
        a, b = self.qm.new(), self.qm.new()
        if self.formalism == "ket_vector":
            if fidelity < 1.0:
                raise BackendUnavailableError("ket_vector formalism cannot represent mixed (Werner) EPR pairs; "
                                              "use network_simulation.formalism: density_matrix")
            self.qm.set([a, b], _PHI_PLUS)
        else:
            self.qm.set([a, b], werner_state(fidelity))
        return a, b

    def depolarize(self, qubit: int, probability: float) -> None:
        if probability <= 0:
            return
        if self.formalism == "ket_vector":
            raise BackendUnavailableError("depolarizing noise requires the density_matrix formalism")
        state = self.qm.get(qubit)
        keys = list(state.keys)
        rho = np.array(state.state, dtype=complex)
        i = keys.index(qubit)
        n = len(keys)
        out = (1 - 0.75 * probability) * rho
        for p in ("X", "Y", "Z"):
            P = _embed(_PAULI[p], i, n)
            out = out + (probability / 4) * P @ rho @ P.conj().T
        self.qm.set(keys, out)

    def bell_measure(self, q1: int, q2: int) -> tuple[int, int]:
        from sequence.components.circuit import Circuit
        c = Circuit(2)
        c.cx(0, 1)
        c.h(0)
        c.measure(0)
        c.measure(1)
        res = self.qm.run_circuit(c, [q1, q2], meas_samp=float(self.rng.random()))
        return int(res[q1]), int(res[q2])

    def apply_pauli(self, qubit: int, x: bool, z: bool) -> None:
        if not (x or z):
            return
        from sequence.components.circuit import Circuit
        c = Circuit(1)
        if x:
            c.x(0)
        if z:
            c.z(0)
        self.qm.run_circuit(c, [qubit])

    def fidelity_phi_plus(self, q1: int, q2: int) -> float:
        state = self.qm.get(q1)
        keys = list(state.keys)
        raw = np.array(state.state, dtype=complex)
        rho = np.outer(raw, raw.conj()) if raw.ndim == 1 else raw
        if q2 not in keys:  # halves are not jointly described -> no entanglement left
            return 0.25
        sub = reduced_density(rho, keys, [q1, q2])
        return float(np.real(_PHI_PLUS.conj() @ sub @ _PHI_PLUS))

    def discard(self, *qubits: Any) -> None:
        for q in qubits:
            if q is not None and q in self.qm.states:
                self.qm.remove(q)

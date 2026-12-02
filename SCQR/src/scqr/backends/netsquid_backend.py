"""NetSquid kernel for the network-simulation backend.

.. warning::
   **Unverified.** NetSquid is distributed only to registered users
   (https://netsquid.org, ``pip install --extra-index-url https://<user>:<pass>@pypi.netsquid.org netsquid``)
   and was not installable in the development environment, so this kernel has
   not been executed. It is written strictly against NetSquid's documented
   1.x core API and is exercised by ``tests/test_network_simulation.py`` (the
   NetSquid tests are skipped automatically when NetSquid is missing). Run
   those tests after installing NetSquid before relying on this backend; the
   SeQUeNCe kernel implements the same interface and is fully tested.

NetSquid APIs used:

* ``netsquid.sim_reset``, ``sim_run``, ``sim_time``, ``set_qstate_formalism``, ``set_random_state``;
* ``pydynaa.Entity`` (``_schedule_after``, ``_wait``), ``pydynaa.EventType``, ``pydynaa.EventHandler``;
* ``netsquid.components.QuantumChannel`` / ``ClassicalChannel`` (``delay=``, ``send``,
  ``ports["recv"].bind_output_handler``, ``models["delay_model"]``) and
  ``netsquid.components.models.delaymodels.FixedDelayModel``;
* ``netsquid.qubits.qubitapi`` (``create_qubits``, ``assign_qstate``, ``depolarize``, ``operate``,
  ``measure``, ``fidelity``, ``discard``) with ``netsquid.qubits.operators`` and ``ketstates``.
"""

from __future__ import annotations

import heapq
import importlib.util
import itertools
from typing import Any, Callable

from scqr.backends.network_sim import SimulationKernel
from scqr.backends.sequence_backend import werner_state
from scqr.errors import BackendUnavailableError
from scqr.hardware.topology import NetworkTopology


def netsquid_available() -> bool:
    return importlib.util.find_spec("netsquid") is not None


class NetSquidKernel(SimulationKernel):
    name = "netsquid"
    time_resolution = 0.0  # floating-point ns clock

    def __init__(self) -> None:
        if not netsquid_available():
            raise BackendUnavailableError(
                "NetSquid is not installed (requires registration at https://netsquid.org); "
                "use network_simulation.backend: sequence")
        self._events = 0

    def setup(self, topology: NetworkTopology, seed: int, formalism: str) -> None:
        import netsquid as ns
        import pydynaa
        from netsquid.components import ClassicalChannel, QuantumChannel

        ns.sim_reset()
        ns.set_qstate_formalism(ns.QFormalism.DM if formalism == "density_matrix" else ns.QFormalism.KET)
        ns.set_random_state(seed=seed)
        self.ns = ns
        self.formalism = formalism
        kernel = self

        class _Scheduler(pydynaa.Entity):
            """Fires queued callbacks; equal-time callbacks run in scheduling order."""

            def __init__(self) -> None:
                self.evtype = pydynaa.EventType("SCQR_CALLBACK", "SCQR scheduled callback")
                self.queue: list = []
                self.counter = itertools.count()
                self._wait(pydynaa.EventHandler(self._fire), entity=self, event_type=self.evtype)

            def schedule(self, delay: float, fn: Callable[..., None], args: tuple) -> None:
                heapq.heappush(self.queue, (ns.sim_time() + delay, next(self.counter), fn, args))
                self._schedule_after(delay, self.evtype)

            def _fire(self, event) -> None:
                _, _, fn, args = heapq.heappop(self.queue)
                kernel._events += 1
                fn(*args)

        self.scheduler = _Scheduler()
        self._qch: dict[tuple[int, int], Any] = {}
        self._cch: dict[tuple[int, int], Any] = {}
        self._pending_q: dict[tuple[int, int], list] = {}
        self._pending_c: dict[tuple[int, int], list] = {}
        for (a, b), link in sorted(topology.links.items()):
            for s, d in ((a, b), (b, a)):
                qc = QuantumChannel(f"qc_{s}_{d}", delay=link.latency)
                cc = ClassicalChannel(f"cc_{s}_{d}", delay=link.latency)
                self._pending_q[(s, d)] = []
                self._pending_c[(s, d)] = []
                qc.ports["recv"].bind_output_handler(lambda msg, key=(s, d): self._deliver(self._pending_q[key], msg))
                cc.ports["recv"].bind_output_handler(lambda msg, key=(s, d): self._deliver(self._pending_c[key], msg))
                self._qch[(s, d)] = qc
                self._cch[(s, d)] = cc

    def _deliver(self, pending: list, msg) -> None:
        # channels have fixed delays, so deliveries on one channel arrive in send order
        self._events += 1
        for item in msg.items:
            cb = pending.pop(0)
            cb(item)

    def now(self) -> float:
        return float(self.ns.sim_time())

    def call_after(self, delay: float, fn: Callable[..., None], *args: Any) -> None:
        self.scheduler.schedule(delay, fn, args)

    def send_classical(self, src: int, dst: int, payload: Any, on_receive: Callable[[Any], None]) -> None:
        self._pending_c[(src, dst)].append(on_receive)
        self._cch[(src, dst)].send(payload)

    def send_qubit(self, src: int, dst: int, qubit: Any, on_receive: Callable[[Any], None]) -> None:
        self._pending_q[(src, dst)].append(on_receive)
        self._qch[(src, dst)].send(qubit)

    def set_link_latency(self, a: int, b: int, latency: float) -> None:
        from netsquid.components.models.delaymodels import FixedDelayModel
        for key in ((a, b), (b, a)):
            for ch in (self._qch[key], self._cch[key]):
                ch.models["delay_model"] = FixedDelayModel(delay=latency)

    def run(self) -> None:
        self.ns.sim_run()

    def events_processed(self) -> int:
        return self._events

    # ---------------------------------------------------------------- quantum
    def new_werner_pair(self, fidelity: float):
        from netsquid.qubits import ketstates as ks
        from netsquid.qubits import qubitapi as qapi
        q1, q2 = qapi.create_qubits(2)
        if self.formalism == "density_matrix":
            qapi.assign_qstate([q1, q2], werner_state(fidelity))
        else:
            if fidelity < 1.0:
                raise BackendUnavailableError("ket formalism cannot represent Werner pairs")
            qapi.assign_qstate([q1, q2], ks.b00)
        return q1, q2

    def depolarize(self, qubit, probability: float) -> None:
        from netsquid.qubits import qubitapi as qapi
        if probability > 0:
            qapi.depolarize(qubit, prob=probability)

    def bell_measure(self, q1, q2) -> tuple[int, int]:
        from netsquid.qubits import operators as ops
        from netsquid.qubits import qubitapi as qapi
        qapi.operate([q1, q2], ops.CNOT)
        qapi.operate(q1, ops.H)
        m1, _ = qapi.measure(q1, observable=ops.Z)
        m2, _ = qapi.measure(q2, observable=ops.Z)
        return int(m1), int(m2)

    def apply_pauli(self, qubit, x: bool, z: bool) -> None:
        from netsquid.qubits import operators as ops
        from netsquid.qubits import qubitapi as qapi
        if x:
            qapi.operate(qubit, ops.X)
        if z:
            qapi.operate(qubit, ops.Z)

    def fidelity_phi_plus(self, q1, q2) -> float:
        from netsquid.qubits import ketstates as ks
        from netsquid.qubits import qubitapi as qapi
        return float(qapi.fidelity([q1, q2], ks.b00, squared=True))

    def discard(self, *qubits: Any) -> None:
        from netsquid.qubits import qubitapi as qapi
        for q in qubits:
            if q is not None:
                qapi.discard(q)

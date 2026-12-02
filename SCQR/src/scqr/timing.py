"""Wall-clock timing of pipeline stages (compiler cost, not simulated time)."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator


class StageTimer:
    """Accumulates wall-clock seconds per named pipeline stage."""

    STAGES = ("parsing", "dag", "communication_graph", "partitioning", "mapping", "routing",
              "scheduling", "congestion_analysis", "rerouting", "repartitioning", "netsquid_simulation",
              "qiskit_validation")

    def __init__(self) -> None:
        self._totals: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - start)

    def add(self, name: str, seconds: float) -> None:
        self._totals[name] = self._totals.get(name, 0.0) + seconds

    def merge(self, other: "StageTimer") -> None:
        for k, v in other._totals.items():
            self.add(k, v)

    def as_dict(self) -> dict[str, float]:
        return dict(self._totals)

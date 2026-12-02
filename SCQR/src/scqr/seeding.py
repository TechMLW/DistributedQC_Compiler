"""Controlled randomness.

All randomized components draw from named streams derived from one
``master_seed`` via :class:`numpy.random.SeedSequence`. A stream name is mapped
to a stable integer spawn key (CRC32), so the same (master_seed, stream) pair
always yields the same random sequence regardless of the order in which streams
are requested. Components never reseed themselves.
"""

from __future__ import annotations

import zlib

import numpy as np


class SeedManager:
    """Derives independent, reproducible random streams from a master seed."""

    def __init__(self, master_seed: int) -> None:
        if master_seed < 0:
            raise ValueError("master_seed must be non-negative")
        self.master_seed = int(master_seed)
        self._used: dict[str, int] = {}

    @staticmethod
    def _key(stream: str) -> int:
        return zlib.crc32(stream.encode("utf-8"))

    def sequence(self, stream: str) -> np.random.SeedSequence:
        key = self._key(stream)
        self._used[stream] = key
        return np.random.SeedSequence(entropy=self.master_seed, spawn_key=(key,))

    def generator(self, stream: str) -> np.random.Generator:
        """A fresh generator for ``stream``. Calling twice returns identical sequences."""
        return np.random.default_rng(self.sequence(stream))

    def int_seed(self, stream: str) -> int:
        """A 31-bit integer seed for libraries that take integer seeds (Qiskit, NetSquid)."""
        return int(self.sequence(stream).generate_state(1, dtype=np.uint32)[0] & 0x7FFFFFFF)

    def child(self, name: str) -> "SeedManager":
        """A derived manager (e.g. for run ``i`` of an experiment)."""
        return SeedManager(self.int_seed(f"child:{name}"))

    @property
    def streams_used(self) -> dict[str, int]:
        return dict(self._used)

    def describe(self) -> dict[str, object]:
        return {"master_seed": self.master_seed, "streams": self.streams_used}

"""Candidate route generation between QPUs.

A :class:`Route` is a *proposal* only - it consumes no capacity. Capacity is
consumed exclusively by committed reservations in the
:class:`~scqr.resources.ledger.ReservationLedger`.

Route candidates are cached per (topology version, source, destination,
metric, k); the cache is safe because candidate *structure* only depends on
the static topology. Congestion-dependent costs are evaluated on top of the
cached candidates at decision time and are never cached.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Iterable

import networkx as nx

from scqr.config import RoutingConfig
from scqr.errors import RoutingError
from scqr.hardware.topology import NetworkTopology, link_key

_WEIGHT_ATTR = {"hops": None, "latency": "latency", "fidelity": "fidelity_cost"}


@dataclass(frozen=True)
class Route:
    """An explicit QPU path, e.g. ``QPU0 -> QPU2 -> QPU5``."""

    nodes: tuple[int, ...]
    latency: float
    fidelity: float  # estimated end-to-end EPR fidelity after entanglement swapping

    @property
    def source(self) -> int:
        return self.nodes[0]

    @property
    def destination(self) -> int:
        return self.nodes[-1]

    @property
    def hops(self) -> int:
        return len(self.nodes) - 1

    @property
    def links(self) -> tuple[tuple[int, int], ...]:
        return tuple(link_key(a, b) for a, b in zip(self.nodes, self.nodes[1:]))

    @property
    def intermediates(self) -> tuple[int, ...]:
        return self.nodes[1:-1]

    def __str__(self) -> str:
        return " -> ".join(f"QPU{n}" for n in self.nodes)

    @property
    def short(self) -> str:
        return "->".join(str(n) for n in self.nodes)

    def to_dict(self) -> dict:
        return {"nodes": list(self.nodes), "hops": self.hops, "latency": self.latency, "fidelity": self.fidelity}


def make_route(topology: NetworkTopology, nodes: Iterable[int]) -> Route:
    nodes = tuple(int(n) for n in nodes)
    if not nodes:
        raise RoutingError("empty route")
    latency, werner = 0.0, 1.0
    for a, b in zip(nodes, nodes[1:]):
        link = topology.link(a, b)
        latency += link.latency
        werner *= (4.0 * link.delivered_fidelity - 1.0) / 3.0
    return Route(nodes, latency, 0.25 + 0.75 * werner if len(nodes) > 1 else 1.0)


class RouteGenerator:
    """Produces shortest, latency-aware and K-shortest candidate routes."""

    def __init__(self, topology: NetworkTopology, cfg: RoutingConfig) -> None:
        self.topology = topology
        self.cfg = cfg
        self._cache: dict[tuple, list[Route]] = {}
        self.cache_hits = 0
        self.cache_misses = 0

    def _check(self, src: int, dst: int) -> None:
        for q in (src, dst):
            if q not in self.topology.qpus:
                raise RoutingError(f"unknown QPU{q}")

    def k_shortest(self, src: int, dst: int, k: int, metric: str = "hops") -> list[Route]:
        self._check(src, dst)
        if src == dst:
            return [make_route(self.topology, (src,))]
        key = (self.topology.version, src, dst, metric, k)
        if self.cfg.use_cache and key in self._cache:
            self.cache_hits += 1
            return list(self._cache[key])
        self.cache_misses += 1
        try:
            gen = nx.shortest_simple_paths(self.topology.graph, src, dst, weight=_WEIGHT_ATTR[metric])
            paths = list(itertools.islice(gen, k))
        except nx.NetworkXNoPath as exc:
            raise RoutingError(f"no path between QPU{src} and QPU{dst}") from exc
        routes = [make_route(self.topology, p) for p in paths]
        if self.cfg.use_cache:
            self._cache[key] = routes
        return list(routes)

    def shortest(self, src: int, dst: int, metric: str | None = None) -> Route:
        return self.k_shortest(src, dst, 1, metric or self.cfg.initial_metric)[0]

    def candidates(self, src: int, dst: int) -> list[Route]:
        """Union of K-shortest paths under each candidate metric, filtered by ``max_extra_hops``."""
        seen: dict[tuple[int, ...], Route] = {}
        for metric in [self.cfg.initial_metric, *self.cfg.candidate_metrics]:
            for r in self.k_shortest(src, dst, self.cfg.k_paths, metric):
                seen.setdefault(r.nodes, r)
        min_hops = min(r.hops for r in seen.values())
        out = [r for r in seen.values() if r.hops <= min_hops + self.cfg.max_extra_hops]
        return sorted(out, key=lambda r: (r.hops, r.latency, r.nodes))

    def avoiding(self, src: int, dst: int, excluded_links: Iterable[tuple[int, int]] = (),
                 excluded_nodes: Iterable[int] = (), metric: str = "latency") -> Route | None:
        """Shortest route that avoids the given links / intermediate QPUs (not cached)."""
        self._check(src, dst)
        excl_links = {link_key(*l) for l in excluded_links}
        excl_nodes = set(excluded_nodes) - {src, dst}
        view = nx.subgraph_view(self.topology.graph,
                                filter_node=lambda n: n not in excl_nodes,
                                filter_edge=lambda a, b: link_key(a, b) not in excl_links)
        try:
            path = nx.shortest_path(view, src, dst, weight=_WEIGHT_ATTR[metric])
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None
        return make_route(self.topology, path)

    def cache_stats(self) -> dict[str, int]:
        return {"hits": self.cache_hits, "misses": self.cache_misses, "entries": len(self._cache)}


def route_extra_hops(route: Route, topology: NetworkTopology) -> float:
    base = topology.hop_distance(route.source, route.destination)
    return 0.0 if math.isinf(base) else route.hops - base

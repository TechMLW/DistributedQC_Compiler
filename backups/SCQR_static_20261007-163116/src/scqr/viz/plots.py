"""Optional matplotlib figures (never used for algorithm correctness).

Colors follow a validated categorical order (blue, orange, aqua for the three
methods / execution kinds); congestion uses the reserved "critical" status
color and is always labelled in text as well; deferral is shown with hatching
so it is not encoded by color alone.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd
    from scqr.result import SCQRResult

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
SEQUENTIAL = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
CRITICAL = "#d03b3b"
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
METHOD_COLORS = {"static": SERIES[0], "global": SERIES[1], "scqr": SERIES[2]}
KIND_COLORS = {"local": SERIES[0], "remote": SERIES[1], "move": SERIES[2], "sync": INK_2}


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6, axis="y")
    ax.set_axisbelow(True)


def _save(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor(SURFACE)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def _seq(u: float) -> str:
    return SEQUENTIAL[min(len(SEQUENTIAL) - 1, max(0, int(u * (len(SEQUENTIAL) - 1) + 0.5)))]


def plot_topology(result: "SCQRResult", path: str | Path) -> Path:
    """QPU topology; link color = peak committed utilization; congested links labelled."""
    topo = result.topology
    util = {}
    for ev in result.congestion_events:
        if ev.resource.startswith("link:"):
            util[ev.resource] = max(util.get(ev.resource, 0.0), ev.utilization)
    g = topo.graph
    pos = nx.spring_layout(g, seed=1)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.set_facecolor(SURFACE)
    ax.axis("off")
    for a, b in g.edges:
        res = f"link:{min(a, b)}-{max(a, b)}"
        congested = res in util
        ax.plot(*zip(pos[a], pos[b]), color=CRITICAL if congested else GRID, linewidth=2.5 if congested else 2,
                zorder=1)
        link = topo.link(a, b)
        label = f"cap {link.capacity}, {link.latency:g}"
        if congested:
            label += f"\ncongested (projected U={util[res]:.2f})"
        mx, my = (pos[a][0] + pos[b][0]) / 2, (pos[a][1] + pos[b][1]) / 2
        ax.text(mx, my, label, fontsize=7, color=INK_2, ha="center", va="center",
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1))
    for n in g.nodes:
        ax.scatter(*pos[n], s=700, color=SERIES[0], edgecolor=SURFACE, linewidth=2, zorder=2)
        qubits = [l for l, e in result.final_mapping.items() if e["qpu"] == n]
        ax.text(*pos[n], f"QPU{n}", color="white", fontsize=8, ha="center", va="center", zorder=3)
        ax.text(pos[n][0], pos[n][1] - 0.16, "q" + ",".join(qubits) if qubits else "", fontsize=7, color=INK,
                ha="center")
    ax.set_title("QPU topology (red = congested link; labels: capacity, latency)", fontsize=9, color=INK)
    return _save(fig, path)


def plot_communication_graph(result: "SCQRResult", path: str | Path) -> Path:
    """Logical communication graph; node color = initial QPU (partition); edge width = interaction weight."""
    g = result.logical_communication_graph.graph
    pos = nx.spring_layout(g, seed=2, weight="weight")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.axis("off")
    qpus = sorted(set(result.initial_partition.values()))
    for a, b, d in g.edges(data=True):
        ax.plot(*zip(pos[a], pos[b]), color=INK_2, linewidth=0.6 + 0.8 * d["weight"], alpha=0.5, zorder=1)
    for n in g.nodes:
        q = result.initial_partition[n]
        ax.scatter(*pos[n], s=300, color=SERIES[qpus.index(q) % len(SERIES)], edgecolor=SURFACE, linewidth=2,
                   zorder=2)
        ax.text(*pos[n], f"q{n}", fontsize=7, color="white", ha="center", va="center", zorder=3)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=SERIES[i % len(SERIES)], label=f"QPU{q}")
               for i, q in enumerate(qpus)]
    ax.legend(handles=handles, fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    ax.set_title("Logical communication graph and initial partition", fontsize=9, color=INK)
    return _save(fig, path)


def plot_utilization(result: "SCQRResult", path: str | Path, resources: Sequence[str] | None = None,
                     limit: int = 8) -> Path:
    """Committed utilization over time for the most loaded communication resources (small multiples)."""
    res = {}
    for r in result.resource_reservations:
        if r["resource_id"].startswith(("link:", "comm:")):
            res.setdefault(r["resource_id"], []).append(r)
    if resources is None:
        resources = sorted(res, key=lambda k: -sum(x["demand"] * (x["end_time"] - x["start_time"]) for x in res[k]))
        resources = resources[:limit]
    n = max(1, len(resources))
    fig, axes = plt.subplots(n, 1, figsize=(7, 1.1 * n + 0.6), sharex=True, squeeze=False)
    thr = result.config["congestion"]["threshold"]
    for ax, r in zip(axes[:, 0], resources):
        _style(ax)
        rs = res.get(r, [])
        pts = sorted({0.0, *(x["start_time"] for x in rs), *(x["end_time"] for x in rs)})
        cap = _capacity_of(result, r)
        ys = [sum(x["demand"] for x in rs if x["start_time"] <= t < x["end_time"]) / cap if cap else 0 for t in pts]
        ax.step(pts, ys, where="post", color=SERIES[0], linewidth=2)
        ax.axhline(thr, color=INK_2, linestyle="--", linewidth=0.8)
        ax.axhline(1.0, color=CRITICAL, linestyle=":", linewidth=0.8)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel(r, fontsize=7, color=INK_2, rotation=0, ha="right", va="center")
    axes[-1, 0].set_xlabel("time", fontsize=8, color=INK_2)
    axes[0, 0].set_title(f"Committed utilization (dashed = congestion threshold {thr:g}, dotted = capacity)",
                         fontsize=9, color=INK)
    return _save(fig, path)


def _capacity_of(result: "SCQRResult", resource: str) -> float:
    kind, ident = resource.split(":", 1)
    if kind == "link":
        a, b = (int(x) for x in ident.split("-"))
        return float(result.topology.link(a, b).effective_capacity)
    qpu = result.topology.qpus[int(ident)]
    return float(qpu.communication_qubits if kind == "comm" else qpu.local_gate_resources)


def plot_timeline(result: "SCQRResult", path: str | Path, max_qubits: int = 32) -> Path:
    """Execution timeline (Gantt) per logical qubit; deferred operations hatched, rerouted outlined."""
    ops = result.scheduled_operations
    qubits = sorted({q for s in ops for q in s.logical_qubits})[:max_qubits]
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(qubits) + 1.2))
    _style(ax)
    ax.grid(color=GRID, linewidth=0.6, axis="x")
    for s in ops:
        if s.kind.value == "sync":
            continue
        for q in s.logical_qubits:
            if q not in qubits:
                continue
            ax.barh(qubits.index(q), s.duration, left=s.start, height=0.7, color=KIND_COLORS[s.kind.value],
                    edgecolor=INK if s.rerouted else SURFACE, linewidth=1.2 if s.rerouted else 0.5,
                    hatch="///" if s.deferred else None)
    ax.set_yticks(range(len(qubits)), [f"q{q}" for q in qubits])
    ax.invert_yaxis()
    ax.set_xlabel("time", fontsize=8, color=INK_2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=KIND_COLORS[k], label=k) for k in ("local", "remote", "move")]
    handles += [plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=INK, hatch="///", label="deferred"),
                plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=INK, linewidth=1.2, label="rerouted")]
    ax.legend(handles=handles, fontsize=7, frameon=False, ncol=5, loc="upper left", bbox_to_anchor=(0, -0.12))
    ax.set_title(f"Execution timeline ({result.policy}, makespan {result.metrics.get('makespan', 0):g})",
                 fontsize=9, color=INK)
    return _save(fig, path)


def plot_routes(result: "SCQRResult", path: str | Path) -> Path:
    """Initial vs reserved routes of rerouted operations on the topology."""
    topo = result.topology
    g = topo.graph
    pos = nx.spring_layout(g, seed=1)
    rerouted = [d for d in result.rerouting_events]
    n = max(1, min(len(rerouted), 6))
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3), squeeze=False)
    for ax, d in zip(axes[0], rerouted[:n] or [None]):
        ax.axis("off")
        for a, b in g.edges:
            ax.plot(*zip(pos[a], pos[b]), color=GRID, linewidth=1.5, zorder=1)
        for n_ in g.nodes:
            ax.scatter(*pos[n_], s=260, color=INK_2, zorder=2)
            ax.text(*pos[n_], str(n_), color="white", fontsize=7, ha="center", va="center", zorder=3)
        if d is None:
            ax.set_title("no rerouted operations", fontsize=8, color=INK_2)
            continue
        for route, color, style in ((d.old_route, CRITICAL, "--"), (d.selected_route, SERIES[2], "-")):
            nodes = [int(x) for x in route.split("->")]
            for a, b in zip(nodes, nodes[1:]):
                ax.plot(*zip(pos[a], pos[b]), color=color, linewidth=2.5, linestyle=style, zorder=1.5)
        ax.set_title(f"op {d.operation_id}: {d.old_route} (dashed) -> {d.selected_route}", fontsize=8, color=INK)
    return _save(fig, path)


def plot_result_figures(result: "SCQRResult", directory: str | Path) -> list[Path]:
    d = Path(directory)
    out = [plot_topology(result, d / "topology.png"), plot_communication_graph(result, d / "communication_graph.png")]
    if result.final_execution_plan is not None:
        out += [plot_utilization(result, d / "utilization.png"), plot_timeline(result, d / "timeline.png"),
                plot_routes(result, d / "routes.png")]
    return out


def plot_experiment(runs: "pd.DataFrame", directory: str | Path,
                    metrics: Iterable[str] = ("makespan", "peak_utilization", "deferred_operations",
                                              "rerouted_operations", "reconsidered_operations",
                                              "total_defer_time")) -> list[Path]:
    """Per-metric distribution across runs, one box per method (fixed method colors)."""
    d = Path(directory)
    paths = []
    methods = [m for m in ("static", "global", "scqr") if m in set(runs["method"])]
    for metric in metrics:
        if metric not in runs.columns:
            continue
        fig, ax = plt.subplots(figsize=(5, 3.2))
        _style(ax)
        data = [runs.loc[runs["method"] == m, metric].astype(float).values for m in methods]
        bp = ax.boxplot(data, patch_artist=True, widths=0.5, medianprops=dict(color=INK, linewidth=1.5))
        for patch, m in zip(bp["boxes"], methods):
            patch.set_facecolor(METHOD_COLORS[m])
            patch.set_edgecolor(SURFACE)
        ax.set_xticks(range(1, len(methods) + 1), methods)
        ax.set_title(f"{metric} across runs (n={len(data[0]) if data else 0} per method)", fontsize=9, color=INK)
        paths.append(_save(fig, d / f"{metric}.png"))
    return paths

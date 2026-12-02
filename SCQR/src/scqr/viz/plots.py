"""Optional matplotlib figures (never used for algorithm correctness).

Colors follow a validated categorical order (blue, orange, aqua for the three
methods / execution kinds); congestion uses the reserved "critical" status
color and is always labelled in text as well; deferral is shown with hatching
so it is not encoded by color alone.
"""

from __future__ import annotations

import math
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402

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


# link status colors; the status is always written in the label too, never encoded by color alone
STATUS_COLORS = {"normal": SERIES[2], "congested": SERIES[3], "saturated": CRITICAL}
ROUTE_BAND = SERIES[0]


def _layout(g) -> dict:
    """Deterministic, evenly spread layout shared by every topology figure of a result."""
    try:
        return nx.kamada_kawai_layout(g)
    except Exception:  # pragma: no cover - disconnected / degenerate graphs
        return nx.spring_layout(g, seed=1)


def _fix_limits(ax, pos: dict, margin: float = 0.15) -> None:
    """Freeze the data limits so label boxes can be measured in pixels before saving."""
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1e-9)
    ax.set_xlim(min(xs) - margin * span, max(xs) + margin * span)
    ax.set_ylim(min(ys) - margin * span, max(ys) + margin * span)


def _draw_edge_labels(ax, pos: dict, labels: Sequence[tuple[tuple[int, int] | int, str, dict]],
                      node_radius_px: float) -> None:
    """Draw edge labels (key ``(a, b)``) and node labels (key ``n``), in priority order, without overlaps.

    Each label slides along its edge; a position is accepted when its rendered box overlaps no node disc
    and no label placed before it, otherwise the least-overlapping position is used. Crossing edges would
    otherwise stack their midpoint labels on top of each other.
    """
    from matplotlib.transforms import Bbox
    renderer = ax.figure.canvas.get_renderer()
    to_px = ax.transData.transform
    placed = [Bbox.from_extents(*(to_px(p) - node_radius_px), *(to_px(p) + node_radius_px)) for p in pos.values()]

    def overlap(bb: Bbox) -> float:
        total = 0.0
        for o in placed:
            w = min(bb.x1, o.x1) - max(bb.x0, o.x0)
            h = min(bb.y1, o.y1) - max(bb.y0, o.y0)
            if w > 0 and h > 0:
                total += w * h
        return total

    from_px = ax.transData.inverted().transform
    for key, text, kw in labels:
        if not isinstance(key, tuple):   # a node label (e.g. a congested comm-qubit pool): around the node
            t = ax.text(*pos[key], text, ha="center", va="center", **kw)
            ext = t.get_window_extent(renderer)
            c = to_px(pos[key])
            best = None
            for dx, dy in ((0, -1), (1, 0), (-1, 0), (0, 1), (1, -1), (-1, -1), (1, 1), (-1, 1)):
                p_px = c + np.array([dx * (node_radius_px + ext.width / 2 + 4),
                                     dy * (node_radius_px + ext.height / 2 + 4)])
                t.set_position(from_px(p_px))
                bb = t.get_window_extent(renderer).padded(2)
                cost = overlap(bb)
                if best is None or cost < best[0]:
                    best = (cost, p_px, bb)
                if cost == 0:
                    break
            t.set_position(from_px(best[1]))
            placed.append(best[2])
            continue
        a, b = key
        kw = dict(kw)
        beside_first = kw.pop("beside", False)   # keep the edge itself visible (e.g. the trigger link)
        t = ax.text(0, 0, text, ha="center", va="center", **kw)
        pa, pb = to_px(pos[a]), to_px(pos[b])
        normal = np.array([pa[1] - pb[1], pb[0] - pa[0]])
        normal = normal / (np.linalg.norm(normal) or 1.0)
        t.set_position(pos[a])
        ext = t.get_window_extent(renderer)
        off = (ext.width * abs(normal[0]) + ext.height * abs(normal[1])) / 2 + 6
        on_edge = [(pa + f * (pb - pa), False) for f in (0.5, 0.4, 0.6, 0.3, 0.7, 0.22, 0.78)]
        beside = [(pa + f * (pb - pa) + s * k * off * normal, True) for k in (1, 1.8) for f in (0.5, 0.35, 0.65) for s in (1, -1)]
        best = None
        for p_px, aside in (beside + on_edge if beside_first else on_edge + beside):
            t.set_position(from_px(p_px))
            bb = t.get_window_extent(renderer).padded(2)
            cost = overlap(bb)
            if best is None or cost < best[0]:
                best = (cost, p_px, aside, bb)
            if cost == 0:
                break
        _, p_px, aside, bb = best
        t.set_position(from_px(p_px))
        if aside:  # leader line from the label back to its edge
            d = p_px - pa
            foot = pa + np.dot(d, pb - pa) / max(np.dot(pb - pa, pb - pa), 1e-9) * (pb - pa)  # nearest edge point
            anchor = from_px(foot)
            ax.plot(*zip(anchor, from_px(p_px)), color=INK_2, linewidth=0.6, zorder=3.5)
        placed.append(bb)


def _reservations_by_resource(result: "SCQRResult") -> dict[str, list[dict]]:
    res: dict[str, list[dict]] = {}
    for r in result.resource_reservations:
        res.setdefault(r["resource_id"], []).append(r)
    return res


def _util_at(result: "SCQRResult", rs: list[dict], resource: str, t: float) -> float:
    """Committed utilization of ``resource`` at instant ``t`` (half-open reservation intervals)."""
    cap = _capacity_of(result, resource)
    load = sum(x["demand"] for x in rs if x["start_time"] <= t < x["end_time"])
    return load / cap if cap else (math.inf if load else 0.0)


def _peak_util(result: "SCQRResult", rs: list[dict], resource: str) -> float:
    return max((_util_at(result, rs, resource, x["start_time"]) for x in rs), default=0.0)


def _status(u: float, threshold: float) -> str:
    if u >= 1.0 - 1e-9:
        return "saturated"
    return "congested" if u >= threshold - 1e-9 else "normal"


def _fmt_u(u: float) -> str:
    return "unavailable" if math.isinf(u) else f"{u:.0%}"


def _link_res(a: int, b: int) -> str:
    return f"link:{min(a, b)}-{max(a, b)}"


def _route_edges(route: str) -> list[tuple[int, int]]:
    nodes = [int(x) for x in route.split("->")]
    return list(zip(nodes, nodes[1:]))


def _status_legend(threshold: float, extra: Sequence = ()) -> list:
    handles = [plt.Line2D([], [], color=STATUS_COLORS["normal"], linewidth=2.5, label=f"normal (U < {threshold:g})"),
               plt.Line2D([], [], color=STATUS_COLORS["congested"], linewidth=2.5,
                          label=f"congested ({threshold:g} <= U < 1)"),
               plt.Line2D([], [], color=STATUS_COLORS["saturated"], linewidth=2.5, label="saturated (U = 1)")]
    return handles + list(extra)


def plot_topology(result: "SCQRResult", path: str | Path) -> Path:
    """QPU topology; links colored and labelled by peak committed utilization; links where SCQR detected
    (projected) congestion during planning are dashed; QPU contents listed beside the graph."""
    topo = result.topology
    thr = result.config["congestion"]["threshold"]
    projected: dict[str, float] = {}
    for ev in result.congestion_events:
        if ev.resource.startswith("link:"):
            projected[ev.resource] = max(projected.get(ev.resource, 0.0), ev.utilization)
    by_res = _reservations_by_resource(result)
    g = topo.graph
    pos = _layout(g)
    fig, ax = plt.subplots(figsize=(8, 5.6))
    ax.set_facecolor(SURFACE)
    ax.axis("off")
    labels = []
    for a, b in g.edges:
        res = _link_res(a, b)
        link = topo.link(a, b)
        u = _peak_util(result, by_res.get(res, []), res)
        status = _status(u, thr)
        color = STATUS_COLORS[status]
        ax.plot(*zip(pos[a], pos[b]), color=color, linewidth=3, zorder=1, solid_capstyle="round")
        if res in projected:
            ax.plot(*zip(pos[a], pos[b]), color=INK, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1.2)
        label = f"{status} {_fmt_u(u)}\ncap {link.capacity}, lat {link.latency:.3g}"
        if res in projected and not math.isclose(projected[res], u, abs_tol=5e-3):
            label += f"\nprojected {_fmt_u(projected[res])}"   # only when SCQR's action changed the outcome
        labels.append(((a, b), label, dict(fontsize=6.5, color=INK, zorder=4, linespacing=1.15, bbox=dict(
            boxstyle="round,pad=0.25", facecolor=SURFACE, edgecolor=color, linewidth=0.8))))
    for n in g.nodes:
        ax.scatter(*pos[n], s=650, color=SERIES[0], edgecolor=SURFACE, linewidth=2, zorder=5)
        ax.text(*pos[n], f"QPU{n}", color="white", fontsize=7.5, ha="center", va="center", zorder=6)
    _fix_limits(ax, pos, 0.12)
    # congested links get the best label spots
    labels.sort(key=lambda x: _link_res(*x[0]) not in projected)
    _draw_edge_labels(ax, pos, labels, math.sqrt(650) / 2 * fig.dpi / 72)
    rows = []
    for n in sorted(g.nodes):
        qubits = sorted((int(l) for l, e in result.final_mapping.items() if e["qpu"] == n))
        rows.append(f"QPU{n}: " + (", ".join(f"q{q}" for q in qubits) if qubits else "(no data qubits)"))
    ax.text(1.02, 0.02, "Logical qubits\n" + "\n".join(rows), transform=ax.transAxes, fontsize=7, color=INK_2,
            va="bottom", ha="left", family="monospace")
    extra = [plt.Line2D([], [], color=INK, linewidth=1.2, linestyle=(0, (4, 3)),
                        label="congestion detected while planning")]
    ax.legend(handles=_status_legend(thr, extra), fontsize=7, frameon=False, loc="upper left",
              bbox_to_anchor=(1.0, 1.0))
    ax.set_title(f"QPU topology ({result.policy}): peak committed link utilization", fontsize=9, color=INK)
    return _save(fig, path)


def plot_congestion_events(result: "SCQRResult", path: str | Path, limit: int = 6) -> Path:
    """One network snapshot per congestion event (SCQR's selective trigger).

    Each panel shows, at the event's peak instant, every link colored by its *committed* utilization, the
    triggering resource with its projected utilization (before the policy acted) next to the committed one,
    the reroute(s) the event caused (old route dashed, new route as a blue band) and how many remote
    operations of that scheduling window were affected vs left untouched.
    """
    topo = result.topology
    thr = result.config["congestion"]["threshold"]
    g = topo.graph
    pos = _layout(g)
    by_res = _reservations_by_resource(result)
    events = list(result.congestion_events)
    reroutes: dict[int, list] = {}
    for d in result.rerouting_events:
        if d.trigger_event_id is not None:
            reroutes.setdefault(d.trigger_event_id, []).append(d)
    # events that led to a reroute first, then the most severe; shown in chronological order
    chosen = sorted(events, key=lambda e: (e.event_id not in reroutes, -min(e.utilization, 1e9), e.event_id))[:limit]
    chosen.sort(key=lambda e: (e.peak_time, e.event_id))
    remote_by_window: dict[int, set[int]] = {}
    for s in result.scheduled_operations:
        if s.kind.value == "remote":
            remote_by_window.setdefault(s.window, set()).add(s.operation_id)
    n = max(1, len(chosen))
    cols = min(n, 3)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.3 * cols, 4.3 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
        ax.set_facecolor(SURFACE)
    if not chosen:
        axes[0, 0].set_title(f"no congestion events ({result.policy})", fontsize=9, color=INK_2)
        return _save(fig, path)
    pending_labels = []
    for ax, ev in zip(axes.flat, chosen):
        t = ev.peak_time
        decisions = reroutes.get(ev.event_id, [])
        new_edges = {tuple(sorted(e)) for d in decisions for e in _route_edges(d.selected_route)}
        old_edges = {tuple(sorted(e)) for d in decisions for e in _route_edges(d.old_route)}
        labels = []
        for a, b in g.edges:
            key = tuple(sorted((a, b)))
            if key in new_edges:
                ax.plot(*zip(pos[a], pos[b]), color=ROUTE_BAND, linewidth=10, alpha=0.25, zorder=0.5,
                        solid_capstyle="round")
            res = _link_res(a, b)
            u = _util_at(result, by_res.get(res, []), res, t)
            ax.plot(*zip(pos[a], pos[b]), color=STATUS_COLORS[_status(u, thr)], linewidth=2.5, zorder=1)
            if key in old_edges:
                ax.plot(*zip(pos[a], pos[b]), color=INK, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1.2)
            if res == ev.resource:  # first in the list: the trigger label gets the best spot
                labels.insert(0, ((a, b), f"projected {_fmt_u(ev.utilization)}\ncommitted {_fmt_u(u)}", dict(
                    fontsize=6.5, color=INK, zorder=4, beside=True,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor=SURFACE, edgecolor=INK, linewidth=1))))
            else:
                labels.append(((a, b), _fmt_u(u), dict(fontsize=6, color=INK_2, zorder=4, bbox=dict(
                    boxstyle="round,pad=0.15", facecolor=SURFACE, edgecolor="none"))))
        comm_trigger = int(ev.resource.split(":")[1]) if ev.resource.startswith("comm:") else None
        for node in g.nodes:
            ring = INK if node == comm_trigger else SURFACE
            ax.scatter(*pos[node], s=330, color=INK_2, edgecolor=ring, linewidth=2.5 if ring == INK else 1.5,
                       zorder=5)
            ax.text(*pos[node], str(node), color="white", fontsize=7, ha="center", va="center", zorder=6)
        if comm_trigger is not None:
            u = _util_at(result, by_res.get(ev.resource, []), ev.resource, t)
            labels.insert(0, (comm_trigger, f"{ev.resource}\nprojected {_fmt_u(ev.utilization)}\n"
                                            f"committed {_fmt_u(u)}", dict(
                fontsize=6.5, color=INK, zorder=7,
                bbox=dict(boxstyle="round,pad=0.25", facecolor=SURFACE, edgecolor=INK, linewidth=1))))
        _fix_limits(ax, pos)
        pending_labels.append((ax, labels))
        affected = sorted(set(ev.affected_operations))
        untouched = len(remote_by_window.get(ev.window, set()) - set(affected))
        ax.set_title(f"event {ev.event_id}: {ev.resource} at t={t:.4g} (window {ev.window})\n"
                     f"{len(affected)} affected, {untouched} untouched remote op(s)", fontsize=8, color=INK)
        lines = [f"affected ops: {affected}"]
        lines += [f"op {d.operation_id}: {d.old_route} -> {d.selected_route}" for d in decisions]
        if not decisions:
            lines.append(f"action: {ev.action}")
        ax.text(0.5, -0.02, "\n".join(textwrap.fill(x, 60) for x in lines), transform=ax.transAxes,
                fontsize=6.5, color=INK_2, ha="center", va="top")
    extra = [plt.Line2D([], [], color=INK, linewidth=1.2, linestyle=(0, (4, 3)), label="old route"),
             plt.Line2D([], [], color=ROUTE_BAND, linewidth=8, alpha=0.25, label="new route (rerouted)"),
             plt.Line2D([], [], marker="o", linestyle="", color=INK_2, markeredgecolor=INK, markeredgewidth=2,
                        markersize=8, label="triggering comm-qubit pool")]
    fig.legend(handles=_status_legend(thr, extra), fontsize=7, frameon=False, loc="lower center",
               ncol=3, bbox_to_anchor=(0.5, -0.02 - 0.03 / rows))
    shown = f"{len(chosen)} of {len(events)}" if len(events) > len(chosen) else f"{len(events)}"
    fig.suptitle(f"Congestion events ({result.policy}, {shown} shown): link colors = committed utilization at "
                 f"the event's peak; trigger threshold {thr:g}", fontsize=9, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    for ax, labels in pending_labels:  # after tight_layout, so measured label boxes match the saved figure
        _draw_edge_labels(ax, pos, labels, math.sqrt(330) / 2 * fig.dpi / 72)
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
    """Committed utilization over time for the most loaded communication resources (small multiples).

    Resources where congestion was detected are always included; each congestion event is marked at its
    peak instant with the *projected* utilization (what would have been committed had the policy not acted),
    so the gap between the marker and the committed curve is the effect of rerouting / deferral.
    """
    res = {k: v for k, v in _reservations_by_resource(result).items() if k.startswith(("link:", "comm:"))}
    events: dict[str, list] = {}
    for ev in result.congestion_events:
        if not math.isinf(ev.utilization):
            events.setdefault(ev.resource, []).append(ev)
    if resources is None:
        resources = sorted(set(res) | set(events), key=lambda k: (
            k not in events, -sum(x["demand"] * (x["end_time"] - x["start_time"]) for x in res.get(k, []))))
        resources = resources[:limit]
    n = max(1, len(resources))
    fig, axes = plt.subplots(n, 1, figsize=(7, 1.1 * n + 0.8), sharex=True, squeeze=False)
    thr = result.config["congestion"]["threshold"]
    top = min(2.0, max([1.0] + [e.utilization for r in resources for e in events.get(r, [])])) + 0.15
    for ax, r in zip(axes[:, 0], resources):
        _style(ax)
        rs = res.get(r, [])
        pts = sorted({0.0, *(x["start_time"] for x in rs), *(x["end_time"] for x in rs)})
        ys = [min(_util_at(result, rs, r, t), top) for t in pts]
        ax.step(pts, ys, where="post", color=SERIES[0], linewidth=2)
        ax.axhline(thr, color=INK_2, linestyle="--", linewidth=0.8)
        ax.axhline(1.0, color=CRITICAL, linestyle=":", linewidth=0.8)
        for ev in events.get(r, []):
            ax.axvline(ev.peak_time, color=SERIES[3], linewidth=0.8, alpha=0.6, zorder=0)
            ax.scatter(ev.peak_time, min(ev.utilization, top - 0.05), marker="v", s=28, color=CRITICAL,
                       edgecolor=SURFACE, linewidth=0.5, zorder=3)
            ax.annotate(_fmt_u(ev.utilization), (ev.peak_time, min(ev.utilization, top - 0.05)), xytext=(5, 5),
                        textcoords="offset points", fontsize=6, color=CRITICAL, va="center")
        ax.set_ylim(0, top)
        ax.set_ylabel(r, fontsize=7, color=INK_2, rotation=0, ha="right", va="center")
    axes[-1, 0].set_xlabel("time", fontsize=8, color=INK_2)
    handles = [plt.Line2D([], [], color=SERIES[0], linewidth=2, label="committed utilization"),
               plt.Line2D([], [], color=INK_2, linestyle="--", linewidth=0.8, label=f"congestion threshold {thr:g}"),
               plt.Line2D([], [], color=CRITICAL, linestyle=":", linewidth=0.8, label="capacity"),
               plt.Line2D([], [], marker="v", linestyle="", color=CRITICAL,
                          label="congestion event: projected U before the policy acted")]
    axes[-1, 0].legend(handles=handles, fontsize=7, frameon=False, ncol=2, loc="upper left",
                       bbox_to_anchor=(0, -0.45))
    axes[0, 0].set_title(f"Committed utilization over time ({result.policy})", fontsize=9, color=INK)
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
    pos = _layout(g)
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
                plot_routes(result, d / "routes.png"), plot_congestion_events(result, d / "congestion_events.png")]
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

"""Figures: link-status classification, congestion-event snapshots, label placement."""

import pytest
from qiskit import QuantumCircuit

from scqr import SCQREngine
from scqr.demos import congestion_circuit, congestion_config
from scqr.viz import plots

MODE = "routing_plus_schedule"


@pytest.fixture(scope="module")
def results():
    return SCQREngine(congestion_config(MODE)).compare(congestion_circuit())


def test_status_thresholds():
    assert plots._status(0.59, 0.6) == "normal"
    assert plots._status(0.6, 0.6) == "congested"
    assert plots._status(1.0, 0.6) == "saturated"


def test_committed_utilization_at_event_peak(results):
    scqr, static = results["scqr"], results["static"]
    ev = next(e for e in scqr.congestion_events if e.resource == "link:0-2")
    by_res = plots._reservations_by_resource(scqr)
    # projected 1.5 before SCQR acted; committed 1.0 after selectively rerouting one operation
    assert ev.utilization == pytest.approx(1.5)
    assert plots._util_at(scqr, by_res["link:0-2"], "link:0-2", ev.peak_time) == pytest.approx(1.0)
    assert plots._peak_util(static, plots._reservations_by_resource(static)["link:0-2"], "link:0-2") <= 1.0


def test_result_figures_include_congestion_events(results, tmp_path):
    for policy, r in results.items():
        names = {p.name for p in plots.plot_result_figures(r, tmp_path / policy)}
        assert {"topology.png", "utilization.png", "routes.png", "congestion_events.png"} <= names
        assert (tmp_path / policy / "congestion_events.png").stat().st_size > 0


def test_congestion_events_figure_without_events(tmp_path):
    qc = QuantumCircuit(12)   # the demo config pins a 12-qubit partition
    qc.h(0)
    qc.cx(0, 1)
    r = SCQREngine(congestion_config(MODE)).run(qc)
    assert not r.congestion_events
    assert plots.plot_congestion_events(r, tmp_path / "events.png").exists()


def test_edge_labels_do_not_overlap_when_space_allows():
    import matplotlib.pyplot as plt
    pos = {0: (0.0, 0.0), 1: (1.0, 1.0), 2: (1.0, 0.0), 3: (0.0, 1.0)}   # edges 0-1 and 2-3 cross mid-way
    fig, ax = plt.subplots(figsize=(4, 4))
    plots._fix_limits(ax, pos)
    labels = [((0, 1), "first label\nline two", {"fontsize": 7}), ((2, 3), "second label\nline two", {"fontsize": 7})]
    plots._draw_edge_labels(ax, pos, labels, 8)
    renderer = fig.canvas.get_renderer()
    a, b = (t.get_window_extent(renderer) for t in ax.texts)
    assert not a.overlaps(b)
    plt.close(fig)


def test_node_label_is_placed_clear_of_edge_labels():
    import matplotlib.pyplot as plt
    pos = {0: (0.0, 0.0), 1: (1.0, 0.0), 2: (0.5, 0.8)}
    fig, ax = plt.subplots(figsize=(4, 4))
    plots._fix_limits(ax, pos)
    labels = [(2, "comm:2\nprojected 100%\ncommitted 100%", {"fontsize": 7}),
              ((0, 2), "50%", {"fontsize": 7}), ((1, 2), "50%", {"fontsize": 7}), ((0, 1), "0%", {"fontsize": 7})]
    plots._draw_edge_labels(ax, pos, labels, 8)
    renderer = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(renderer) for t in ax.texts]
    assert not any(boxes[i].overlaps(boxes[j]) for i in range(len(boxes)) for j in range(i + 1, len(boxes)))
    plt.close(fig)

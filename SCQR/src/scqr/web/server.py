"""Interactive dashboard server: ``python -m scqr serve``.

A small standard-library HTTP server (no extra dependencies) serving a single
page (``dashboard.html``) and a JSON API:

``GET  /api/options`` - workloads (with default parameters), demos, examples, policies, modes, defaults
``POST /api/run``     - run SCQR on a workload / demo / example / OpenQASM / job stream with config
                        overrides and selected policies; returns everything the page visualises

Runs are executed one at a time (a lock serialises them). The server binds to
``127.0.0.1`` by default: it executes user-supplied circuits and configuration
and is meant as a local research tool, not a public service.
"""

from __future__ import annotations

import functools
import inspect
import json
import re
import math
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping

import networkx as nx

from scqr.config import EXECUTION_MODES, SCQRConfig
from scqr.demos import SCENARIOS
from scqr.engine import POLICIES, SCQREngine
from scqr.errors import SCQRError
from scqr.experiments.workloads import (
    _REGISTRY, NamedCircuit, available_workloads, build_workload, load_circuit_file, load_circuits,
    loads_qasm,
)
from scqr.result import SCQRResult, StreamResult

HTML = Path(__file__).with_name("dashboard.html")
EXAMPLES_DIR = Path(__file__).resolve().parents[3] / "examples"
MAX_OPERATIONS = 20_000          # refuse runs that would make the page unusable
_RUN_LOCK = threading.Lock()


# --------------------------------------------------------------------------- options
def _workload_defaults(name: str) -> dict[str, Any]:
    sig = inspect.signature(_REGISTRY[name])
    out = {}
    for p in sig.parameters.values():
        if p.name in ("rng",) or p.default is inspect.Parameter.empty:
            continue
        if isinstance(p.default, (int, float, bool, str)):
            out[p.name] = p.default
    return out


def options() -> dict[str, Any]:
    cfg = SCQRConfig()
    examples = sorted(p.name for p in EXAMPLES_DIR.glob("*.py")) if EXAMPLES_DIR.exists() else []
    return {
        "circuit_files": circuit_files(),
        "workloads": {w: _workload_defaults(w) for w in available_workloads()},
        "demos": sorted(SCENARIOS),
        "examples": examples,
        "policies": list(POLICIES),
        "modes": [m for m in EXECUTION_MODES if m != "netsquid"],
        "defaults": {
            "qpus.count": cfg.qpus.count, "qpus.qubits_per_qpu": cfg.qpus.qubits_per_qpu,
            "qpus.communication_qubits": cfg.qpus.communication_qubits,
            "network.topology": cfg.network.topology, "network.density": cfg.network.density,
            "network.link_capacity.min": cfg.network.link_capacity.min,
            "network.link_capacity.max": cfg.network.link_capacity.max,
            "network.latency.min": cfg.network.latency.min, "network.latency.max": cfg.network.latency.max,
            "congestion.threshold": cfg.congestion.threshold, "timing.epr_generation": cfg.timing.epr_generation,
            "simulation.seed": cfg.simulation.seed, "runtime.epr_success_probability": 1.0,
            "partitioning.method": cfg.partitioning.method,
        },
        "topologies": ["random", "line", "ring", "grid", "star", "full"],
        "partitioners": ["communication_aware", "sequential", "round_robin", "random"],
    }


@functools.lru_cache(maxsize=1)
def _circuit_file_index() -> tuple[tuple[str, str], ...]:
    """(name, relative file) of every circuit defined under examples/ (recursively)."""
    if not EXAMPLES_DIR.exists():
        return ()
    out = []
    for c in load_circuits(EXAMPLES_DIR, recursive=True, skip_invalid=True):
        out.append((c.name, str(Path(c.source).relative_to(EXAMPLES_DIR))))
    return tuple(out)


def circuit_files() -> list[dict[str, str]]:
    return [{"name": n, "file": f} for n, f in _circuit_file_index()]


def _multi_circuits(source: Mapping[str, Any]) -> list[NamedCircuit]:
    """Circuits of a 'multi' source: example files (by relative path) plus pasted OpenQASM blocks."""
    out: list[NamedCircuit] = []
    files = [str(f) for f in source.get("files", [])]
    for f in files:
        path = (EXAMPLES_DIR / f).resolve()
        if EXAMPLES_DIR.resolve() not in path.parents:
            raise SCQRError(f"circuit file {f!r} is outside the examples directory")
    if files:
        from_files = load_circuits([str(EXAMPLES_DIR / f) for f in files])
        wanted = set(source.get("names") or [c.name for c in from_files])   # a .py may define several
        out += [c for c in from_files if c.name in wanted]
    blocks = [b.strip() for b in re.split(r"^\s*---\s*$", source.get("qasm", "") or "", flags=re.M) if b.strip()]
    for i, text in enumerate(blocks):
        try:
            qc = loads_qasm(text)
        except Exception as exc:
            raise SCQRError(f"pasted OpenQASM block {i + 1}: {exc}") from exc
        out.append(NamedCircuit(f"qasm{i + 1}", qc, "pasted"))
    if not out:
        raise SCQRError("select at least one circuit file or paste at least one OpenQASM program")
    for c in out:
        n_ops = len(getattr(c.workload, "data", c.workload))
        if n_ops > MAX_OPERATIONS:
            raise SCQRError(f"circuit {c.name} has {n_ops} instructions; the dashboard limit is {MAX_OPERATIONS}")
    return out


# --------------------------------------------------------------------------- run
def _clean(v: Any) -> Any:
    """JSON-safe values (no inf/nan)."""
    if isinstance(v, float):
        return None if math.isnan(v) else (1e308 if v == math.inf else -1e308 if v == -math.inf else v)
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


def _overrides(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Dashboard fields -> dotted config overrides (ranges are folded into {min, max})."""
    out: dict[str, Any] = {}
    ranges: dict[str, dict[str, float]] = {}
    for key, value in raw.items():
        if value is None or value == "":
            continue
        if key.endswith(".min") or key.endswith(".max"):
            base, bound = key.rsplit(".", 1)
            ranges.setdefault(base, {})[bound] = float(value)
        else:
            out[key] = value
    for base, r in ranges.items():
        lo, hi = r.get("min", r.get("max")), r.get("max", r.get("min"))
        out[base] = {"min": min(lo, hi), "max": max(lo, hi)}
    return out


def _workload(source: Mapping[str, Any], engine: SCQREngine):
    kind = source.get("type", "workload")
    if kind == "workload":
        from scqr.seeding import SeedManager
        params = _typed_params(source.get("name", ""), source.get("params", {}))
        rng = SeedManager(engine.config.simulation.seed).generator("workload")
        return build_workload(source["name"], rng, **params)
    if kind == "example":
        name = Path(source["name"]).name
        return load_circuit_file(EXAMPLES_DIR / name)
    if kind == "qasm":
        text = source.get("qasm", "")
        return loads_qasm(text)
    raise SCQRError(f"unknown source type {kind!r}")


def _typed_params(name: str, params: Mapping[str, Any]) -> dict[str, Any]:
    if name not in _REGISTRY:
        raise SCQRError(f"unknown workload '{name}'; available: {available_workloads()}")
    defaults = _workload_defaults(name)
    out = {}
    for k, v in params.items():
        if k not in defaults:
            raise SCQRError(f"workload '{name}' has no parameter '{k}'")
        d = defaults[k]
        out[k] = (str(v).lower() in ("1", "true", "yes")) if isinstance(d, bool) else type(d)(v)
    return out


def run_request(req: Mapping[str, Any]) -> dict[str, Any]:
    """Execute a dashboard run request and build the visualisation payload."""
    source = req.get("source", {"type": "demo", "name": "congestion"})
    policies = [p for p in req.get("policies", ["static", "global", "scqr"]) if p in POLICIES] or ["scqr"]
    mode = req.get("mode") or "routing_plus_schedule"
    if mode not in EXECUTION_MODES:
        raise SCQRError(f"unknown mode {mode!r}")
    if source.get("type") == "demo":
        if source.get("name") not in SCENARIOS:
            raise SCQRError(f"unknown demo {source.get('name')!r}; available: {sorted(SCENARIOS)}")
        cfg = SCENARIOS[source["name"]]["config"](mode)
        circuit = SCENARIOS[source["name"]]["circuit"]()
        extra = _overrides({k: v for k, v in req.get("config", {}).items()
                            if k.startswith(("congestion.", "timing.", "runtime.", "scqr.", "simulation.seed",
                                             "dynamics."))})
        cfg = cfg.with_overrides({"output.log_level": "ERROR", **extra})
        engine = SCQREngine(cfg)
    else:
        engine = SCQREngine.from_config({"simulation": {"mode": mode}, "output": {"log_level": "ERROR"},
                                         "validation": {"qiskit_shots": 2048}},
                                        overrides=_overrides(req.get("config", {})))
        circuit = None if source.get("type") in ("stream", "multi") else _workload(source, engine)
    t0 = time.perf_counter()
    if source.get("type") == "multi":
        circuits = _multi_circuits(source)
        if source.get("together"):
            gap = float(source.get("arrival_gap", 0) or 0)
            results = engine.run_together(circuits, arrivals=[i * gap for i in range(len(circuits))],
                                          policies=policies,
                                          mode=mode if mode not in ("runtime_simulation", "routing_only") else None)
            payload = {"kind": "stream", "results": {p: stream_payload(r) for p, r in results.items()}}
        else:
            batch = engine.compare_many(circuits, policies=policies, mode=mode)
            entries = []
            for e in batch.entries:
                if e.results is None:
                    entries.append({"name": e.name, "error": e.error, "results": None, "topology": None})
                else:
                    first_r = next(iter(e.results.values()))
                    entries.append({"name": e.name, "error": None, "topology": topology_payload(first_r),
                                    "results": {p: result_payload(r) for p, r in e.results.items()}})
            ok = [x for x in entries if x["results"]]
            payload = {"kind": "batch", "circuits": entries,
                       "topology": ok[0]["topology"] if ok else None}
            payload["elapsed_seconds"] = time.perf_counter() - t0
            payload["policies"] = policies
            payload["mode"] = mode
            return _clean(payload)
    elif source.get("type") == "stream":
        s = source
        jobs = engine.generate_jobs(int(s.get("jobs", 6)), float(s.get("arrival_rate", 0.01)), s["name"],
                                    _typed_params(s["name"], s.get("params", {})))
        results = engine.compare_stream(jobs, policies=policies, mode=mode if mode != "runtime_simulation" else None)
        payload = {"kind": "stream", "results": {p: stream_payload(r) for p, r in results.items()}}
    else:
        n_ops = len(getattr(circuit, "data", circuit))
        if n_ops > MAX_OPERATIONS:
            raise SCQRError(f"circuit has {n_ops} instructions; the dashboard limit is {MAX_OPERATIONS}")
        results = engine.compare(circuit, policies=policies, mode=mode)
        payload = {"kind": "circuit", "results": {p: result_payload(r) for p, r in results.items()}}
    first = next(iter(results.values()))
    payload["topology"] = topology_payload(first)
    payload["elapsed_seconds"] = time.perf_counter() - t0
    payload["policies"] = policies
    payload["mode"] = mode
    return _clean(payload)


# --------------------------------------------------------------------------- payloads
def topology_payload(r: SCQRResult | StreamResult) -> dict[str, Any]:
    topo = r.topology
    pos = nx.spring_layout(topo.graph, seed=7) if topo.num_qpus > 1 else {next(iter(topo.qpus)): (0.0, 0.0)}
    return {"qpus": [{"id": q.qpu_id, "x": float(pos[q.qpu_id][0]), "y": float(pos[q.qpu_id][1]),
                      "qubits": q.qubit_capacity, "comm": q.communication_qubits} for q in topo.qpus.values()],
            "links": [{"a": l.source_qpu, "b": l.destination_qpu, "capacity": l.effective_capacity,
                       "latency": l.latency, "fidelity": l.delivered_fidelity} for l in topo.links.values()]}


def _utilization(reservations: list[dict[str, Any]], r) -> dict[str, list[list[float]]]:
    by_res: dict[str, list[dict[str, Any]]] = {}
    for x in reservations:
        if x["resource_id"].startswith(("link:", "comm:")):
            by_res.setdefault(x["resource_id"], []).append(x)
    out = {}
    for res, rs in by_res.items():
        kind, ident = res.split(":")
        if kind == "link":
            a, b = (int(v) for v in ident.split("-"))
            cap = r.topology.link(a, b).effective_capacity
        else:
            cap = r.topology.qpus[int(ident)].communication_qubits
        pts = sorted({0.0, *(x["start_time"] for x in rs), *(x["end_time"] for x in rs)})
        out[res] = [[t, (sum(x["demand"] for x in rs if x["start_time"] <= t < x["end_time"]) / cap) if cap else 0]
                    for t in pts]
    return out


def _ops(scheduled) -> list[dict[str, Any]]:
    return [{"id": s.operation_id, "label": s.label, "kind": s.kind.value, "qubits": list(s.logical_qubits),
             "qpus": list(s.qpus), "start": s.start, "end": s.end, "ready": s.ready_time,
             "route": list(s.route.nodes) if s.route else None,
             "initial_route": list(s.initial_route.nodes) if s.initial_route else None,
             "rerouted": s.rerouted, "deferred": s.deferred, "condition": s.condition_text}
            for s in scheduled]


def result_payload(r: SCQRResult) -> dict[str, Any]:
    peak_links: dict[str, float] = {}
    for e in r.congestion_events:
        peak_links[e.resource] = max(peak_links.get(e.resource, 0.0), e.utilization)
    out = {
        "metrics": r.metrics,
        "operations": _ops(r.scheduled_operations),
        "utilization": _utilization(r.resource_reservations, r),
        "projected_peaks": peak_links,
        "congestion_events": [e.to_dict() for e in r.congestion_events],
        "decisions": [d.to_dict() for d in r.rerouting_decisions],
        "deferrals": [d.to_dict() for d in r.deferred_operations],
        "repartitions": [e.to_dict() for e in r.repartition_events],
        "partition": r.initial_partition,
        "final_mapping": r.final_mapping,
        "notes": r.notes,
        "validation": (r.quantum_results or {}).get("validation"),
    }
    if r.network_statistics:
        out["network"] = {k: v for k, v in r.network_statistics.items() if k not in ("events", "operations")}
    if r.runtime_statistics:
        rt = r.runtime_statistics
        out["runtime"] = {k: v for k, v in rt.items() if k not in ("events", "operations")}
        out["runtime_operations"] = [{"id": o["operation_id"], "label": o["label"], "kind": o["kind"],
                                      "start": o["simulated_start"], "end": o["simulated_end"]}
                                     for o in rt["operations"]]
    return out


def stream_payload(r: StreamResult) -> dict[str, Any]:
    ops = _ops(r.scheduled_operations)
    blocks = sorted((j["operation_offset"], j["job_id"]) for j in r.jobs)
    for o in ops:  # tag every operation with its job (ids are offset per job)
        o["job"] = max((jid for off, jid in blocks if off <= o["id"]), default=None)
    reservations = [x.to_dict() for s in r.scheduled_operations for x in s.reservations]
    return {"metrics": r.metrics, "jobs": r.jobs, "operations": ops,
            "utilization": _utilization(reservations, r),
            "congestion_events": r.congestion_events, "decisions": r.rerouting_events,
            "deferrals": r.deferred_operations, "notes": r.notes,
            "network": ({k: v for k, v in r.network_statistics.items() if k not in ("events", "operations")}
                        if r.network_statistics else None),
            "validations": r.validations}


# --------------------------------------------------------------------------- HTTP
class _Handler(BaseHTTPRequestHandler):
    server_version = "SCQRDashboard/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:  # quieter console
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: Any) -> None:
        self._send(code, json.dumps(obj, default=str).encode("utf-8"), "application/json")

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        if self.path in ("/", "/index.html"):
            self._send(200, HTML.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/options":
            self._json(200, options())
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/run":
            self._json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", 0))
        if length > 2_000_000:
            self._json(413, {"error": "request too large"})
            return
        try:
            req = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError as exc:
            self._json(400, {"error": f"invalid JSON: {exc}"})
            return
        if not _RUN_LOCK.acquire(timeout=1):
            self._json(409, {"error": "another run is in progress"})
            return
        try:
            self._json(200, run_request(req))
        except (SCQRError, ValueError, KeyError) as exc:
            self._json(400, {"error": str(exc)})
        except Exception as exc:  # surfaced to the page, never swallowed
            self._json(500, {"error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-3000:]})
        finally:
            _RUN_LOCK.release()


def make_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), _Handler)


def serve(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = False) -> None:
    httpd = make_server(host, port)
    url = f"http://{host}:{httpd.server_address[1]}/"
    print(f"SCQR dashboard running at {url}  (Ctrl+C to stop)")
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()

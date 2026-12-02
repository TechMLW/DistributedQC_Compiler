"""Dashboard API (payload builders) and HTTP server."""

import json
import threading
import urllib.request

import pytest

from scqr.web.server import make_server, options, run_request
from scqr.errors import SCQRError


def test_options_describe_workloads_and_modes():
    o = options()
    assert "communication_pairs" in o["workloads"] and o["workloads"]["ghz"]["num_qubits"] == 8
    assert "runtime_simulation" in o["modes"] and "netsquid" not in o["modes"]
    assert set(o["policies"]) == {"static", "global", "scqr"} and "congestion" in o["demos"]


def test_run_request_demo_with_outage_and_overrides():
    p = run_request({"source": {"type": "demo", "name": "congestion"}, "policies": ["static", "scqr"],
                     "mode": "routing_plus_schedule",
                     "config": {"dynamics.events": [{"time": 0, "link": [0, 2], "type": "down"},
                                                    {"time": 400, "link": [0, 2], "type": "up"}]}})
    assert p["kind"] == "circuit" and set(p["results"]) == {"static", "scqr"}
    scqr = p["results"]["scqr"]
    assert scqr["metrics"]["makespan"] < p["results"]["static"]["metrics"]["makespan"]
    assert any(o["rerouted"] for o in scqr["operations"]) and scqr["utilization"]
    assert {q["id"] for q in p["topology"]["qpus"]} == {0, 1, 2, 3, 4}
    json.dumps(p, allow_nan=False)   # strictly JSON (no inf / nan)


def test_run_request_workload_qasm_and_stream():
    p = run_request({"source": {"type": "workload", "name": "ghz", "params": {"num_qubits": "6"}},
                     "config": {"qpus.count": 3, "qpus.qubits_per_qpu": 2, "network.topology": "line",
                                "network.link_capacity.min": 2, "network.link_capacity.max": 2},
                     "policies": ["scqr"], "mode": "qiskit_simulation"})
    assert p["results"]["scqr"]["validation"]["passed"]
    q = run_request({"source": {"type": "qasm", "qasm": 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[4];'
                                                       'creg c[4];h q[0];cx q[0],q[3];measure q->c;'},
                     "config": {"qpus.qubits_per_qpu": 1}, "policies": ["scqr"], "mode": "runtime_simulation"})
    assert "runtime" in q["results"]["scqr"] and q["results"]["scqr"]["runtime_operations"]
    s = run_request({"source": {"type": "stream", "name": "communication_pairs",
                                "params": {"num_qubits": 6, "num_pairs": 6}, "jobs": 3, "arrival_rate": 0.02},
                     "config": {"qpus.count": 4, "qpus.qubits_per_qpu": 3}, "policies": ["static", "scqr"]})
    assert s["kind"] == "stream" and len(s["results"]["scqr"]["jobs"]) == 3
    assert {o["job"] for o in s["results"]["scqr"]["operations"]} == {0, 1, 2}


def test_run_request_errors_are_clear():
    with pytest.raises(SCQRError, match="unknown workload"):
        run_request({"source": {"type": "workload", "name": "nope"}})
    with pytest.raises(SCQRError, match="no parameter"):
        run_request({"source": {"type": "workload", "name": "ghz", "params": {"bogus": 1}}})
    with pytest.raises(SCQRError, match="unknown demo"):
        run_request({"source": {"type": "demo", "name": "nope"}})


def test_http_server_serves_page_and_api():
    httpd = make_server("127.0.0.1", 0)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        html = urllib.request.urlopen(base + "/").read().decode()
        assert "<title>SCQR Dashboard</title>" in html
        assert json.loads(urllib.request.urlopen(base + "/api/options").read())["policies"]
        req = urllib.request.Request(base + "/api/run", method="POST", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"source": {"type": "demo", "name": "deferral"},
                                                      "policies": ["scqr"]}).encode())
        body = json.loads(urllib.request.urlopen(req).read())
        assert body["results"]["scqr"]["deferrals"]
        bad = urllib.request.Request(base + "/api/run", method="POST", data=b'{"source": {"type": "xyz"}}')
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(bad)
        assert e.value.code == 400
    finally:
        httpd.shutdown()
        httpd.server_close()

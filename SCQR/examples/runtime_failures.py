"""Runtime adaptivity: stochastic entanglement, an announced outage and an unannounced failure.

    python examples/runtime_failures.py
"""

from scqr.demos import congestion_circuit, congestion_config
from scqr.hardware.dynamics import LinkEvent, NetworkDynamics


def build_circuit():
    return congestion_circuit()


if __name__ == "__main__":
    from scqr import SCQREngine

    cfg = congestion_config("runtime_simulation").with_overrides({
        "runtime.epr_success_probability": 0.3,
        "dynamics.events": [{"time": 400, "link": [1, 2], "type": "down"},     # announced maintenance
                            {"time": 700, "link": [1, 2], "type": "up"}],
        "output.log_level": "ERROR"})
    engine = SCQREngine(cfg)
    prepared = engine.prepare(build_circuit())
    # add an unannounced failure the planner cannot foresee
    events = list(prepared.dynamics.events) + [LinkEvent(20.0, (0, 2), "down", None, "random_failure"),
                                               LinkEvent(650.0, (0, 2), "up", None, "random_failure")]
    prepared.dynamics = NetworkDynamics(prepared.topology, events)
    for policy in ("static", "global", "scqr"):
        r = engine.run(prepared=prepared, policy=policy)
        m = r.metrics
        print(f"{policy:<7} planned makespan {m['makespan']:>6g} | runtime makespan {m['rt_makespan']:>7.1f} "
              f"reroutes {m['rt_reroutes']} aborts {m['rt_aborted_operations']} failed attempts "
              f"{m['rt_failed_attempts']} occupancy violations {m['rt_occupancy_violations']}")
        for d in r.runtime_statistics["runtime_decisions"][:2]:
            print("        ", d["reason"])

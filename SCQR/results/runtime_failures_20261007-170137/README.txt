SCQR experiment 'runtime_failures'
master_seed=31 runs=20 sweep points=2 (total 40 runs x 3 methods)
mode=runtime_simulation workload={'name': 'communication_pairs', 'params': {'num_qubits': 16, 'num_pairs': 30}}

Files:
  experiment.yaml       resolved experiment + base configuration
  seeds.json            master seed and every derived run seed
  runs.csv / runs.json  one row per (sweep point, run, method) with all scalar metrics
  summary.csv           mean / std / 95% CI per sweep point and method
  paired_vs_static.csv  paired per-run differences vs static routing (lower/equal/higher counts)
  traces/               per-run results, schedules, congestion/rerouting events, reservations
  experiment_log.jsonl  structured decision log

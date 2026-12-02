SCQR experiment 'pairs50_runs50'
master_seed=2024 runs=50 sweep points=1 (total 50 runs x 3 methods)
mode=routing_plus_schedule workload={'name': 'communication_pairs', 'params': {'num_qubits': 20, 'num_pairs': 50, 'single_qubit_density': 0.3}}

Files:
  experiment.yaml       resolved experiment + base configuration
  seeds.json            master seed and every derived run seed
  runs.csv / runs.json  one row per (sweep point, run, method) with all scalar metrics
  summary.csv           mean / std / 95% CI per sweep point and method
  paired_vs_static.csv  paired per-run differences vs static routing (lower/equal/higher counts)
  traces/               per-run results, schedules, congestion/rerouting events, reservations
  experiment_log.jsonl  structured decision log

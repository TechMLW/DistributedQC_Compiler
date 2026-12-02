SCQR experiment 'stream_jobs'
master_seed=77 runs=10 sweep points=2 (total 20 runs x 3 methods)
mode=routing_plus_schedule workload={'name': 'communication_pairs', 'params': {'num_qubits': 10, 'num_pairs': 15}, 'stream': {'jobs': 12, 'arrival_rate': 0.02}}

Files:
  experiment.yaml       resolved experiment + base configuration
  seeds.json            master seed and every derived run seed
  runs.csv / runs.json  one row per (sweep point, run, method) with all scalar metrics
  summary.csv           mean / std / 95% CI per sweep point and method
  paired_vs_static.csv  paired per-run differences vs static routing (lower/equal/higher counts)
  traces/               per-run results, schedules, congestion/rerouting events, reservations
  experiment_log.jsonl  structured decision log

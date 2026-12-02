SCQR experiment 'my_test'
master_seed=5 runs=20 sweep points=1 (total 20 runs x 3 methods)
mode=routing_plus_schedule workload={'files': ['/home/pdave9876/DQCode/SCQR/experiments/../my_circuits'], 'together': False}

Files:
  experiment.yaml       resolved experiment + base configuration
  seeds.json            master seed and every derived run seed
  runs.csv / runs.json  one row per (sweep point, run, method) with all scalar metrics
  summary.csv           mean / std / 95% CI per sweep point and method
  paired_vs_static.csv  paired per-run differences vs static routing (lower/equal/higher counts)
  traces/               per-run results, schedules, congestion/rerouting events, reservations
  experiment_log.jsonl  structured decision log

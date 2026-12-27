# Measured recommendation results

These are measurements from real Amazon Reviews 2023 data, not CI fixtures.
The frozen test cohort contains 93 queries. A single-seed warm-catalog experiment does not establish a general recommendation-quality improvement.

| Model | Domain | History | Inference | Queries | Recall@10 | NDCG@10 | MRR | Coverage | p50 ms | p95 ms |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| popular | All_Beauty | cross | cpu | 52 | 0.0000 | 0.0000 | 0.0034 | 0.0024 | 0.295 | 0.355 |
| popular | Health_and_Personal_Care | cross | cpu | 41 | 0.1463 | 0.0725 | 0.0558 | 0.0041 | 0.172 | 0.187 |
| itemknn | All_Beauty | cross | cpu | 52 | 0.0000 | 0.0000 | 0.0008 | 0.0961 | 0.279 | 0.331 |
| itemknn | Health_and_Personal_Care | cross | cpu | 41 | 0.0000 | 0.0000 | 0.0060 | 0.1245 | 0.201 | 0.233 |
| als | All_Beauty | cross | cpu | 52 | 0.0000 | 0.0000 | 0.0030 | 0.0654 | 1.109 | 1.224 |
| als | Health_and_Personal_Care | cross | cpu | 41 | 0.0976 | 0.0441 | 0.0321 | 0.0734 | 0.929 | 1.003 |
| causal | All_Beauty | cross | cuda | 52 | 0.0192 | 0.0121 | 0.0126 | 0.0116 | 1.418 | 1.607 |
| causal | Health_and_Personal_Care | cross | cuda | 41 | 0.1707 | 0.0700 | 0.0442 | 0.0111 | 1.059 | 1.194 |
| masked | All_Beauty | cross | cuda | 52 | 0.0000 | 0.0000 | 0.0043 | 0.0052 | 1.140 | 1.208 |
| masked | Health_and_Personal_Care | cross | cuda | 41 | 0.0732 | 0.0346 | 0.0317 | 0.0067 | 1.000 | 1.079 |
| popular | All_Beauty | single | cpu | 52 | 0.0000 | 0.0000 | 0.0034 | 0.0024 | 0.300 | 0.337 |
| itemknn | All_Beauty | single | cpu | 52 | 0.0000 | 0.0000 | 0.0008 | 0.0824 | 0.283 | 0.313 |
| als | All_Beauty | single | cpu | 52 | 0.0000 | 0.0000 | 0.0042 | 0.0774 | 1.068 | 1.139 |
| causal | All_Beauty | single | cuda | 52 | 0.0192 | 0.0069 | 0.0065 | 0.0114 | 1.327 | 1.386 |
| masked | All_Beauty | single | cuda | 52 | 0.0000 | 0.0000 | 0.0029 | 0.0116 | 1.131 | 1.223 |
| popular | Health_and_Personal_Care | single | cpu | 41 | 0.1463 | 0.0725 | 0.0558 | 0.0041 | 0.174 | 0.196 |
| itemknn | Health_and_Personal_Care | single | cpu | 41 | 0.0244 | 0.0073 | 0.0064 | 0.1079 | 0.205 | 0.232 |
| als | Health_and_Personal_Care | single | cpu | 41 | 0.0244 | 0.0105 | 0.0128 | 0.1038 | 0.905 | 1.030 |
| causal | Health_and_Personal_Care | single | cuda | 41 | 0.0976 | 0.0373 | 0.0229 | 0.0122 | 1.135 | 1.256 |
| masked | Health_and_Personal_Care | single | cuda | 41 | 0.1220 | 0.0602 | 0.0455 | 0.0096 | 0.976 | 1.051 |

MRR uses the complete candidate ranking. Recall and hit rate coincide for a single relevant target. Latency includes scoring and deterministic full-catalog ranking after one warm-up per domain; it excludes HTTP and database overhead. Values are hardware-specific.

`freeze.json` records selected hyperparameters, epoch losses, validation metrics, random seed, runtime versions, source hashes and artifact checksums. `validation.json` includes every candidate, including candidates that were not selected. No test metric was used for selection.

The source hashes in the frozen run identify the ML implementation; API and documentation changes do not change the trained models.
See [source provenance](source_revision.json) for the frozen source hashes and any independently verified historical revision.

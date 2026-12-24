# Measured development results

These are measurements from real Amazon Reviews 2023 data, not CI fixtures.
The frozen test cohort is small: interpret the values as a reproducible engineering experiment, not evidence of a general recommendation-quality improvement.

| Model | Domain | History | Queries | Recall@10 | NDCG@10 | MRR | Coverage | p50 ms | p95 ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| popular | All_Beauty | cross | 9 | 0.0000 | 0.0000 | 0.0056 | 0.0062 | 0.108 | 0.137 |
| popular | Health_and_Personal_Care | cross | 15 | 0.3333 | 0.1013 | 0.0417 | 0.0119 | 0.068 | 0.087 |
| itemknn | All_Beauty | cross | 9 | 0.0000 | 0.0000 | 0.0124 | 0.0455 | 0.178 | 0.212 |
| itemknn | Health_and_Personal_Care | cross | 15 | 0.0667 | 0.0421 | 0.0347 | 0.1128 | 0.122 | 0.134 |
| als | All_Beauty | cross | 9 | 0.0000 | 0.0000 | 0.0108 | 0.0492 | 0.272 | 0.299 |
| als | Health_and_Personal_Care | cross | 15 | 0.0000 | 0.0000 | 0.0092 | 0.1171 | 0.194 | 0.208 |
| causal | All_Beauty | cross | 9 | 0.0000 | 0.0000 | 0.0088 | 0.0149 | 0.475 | 0.546 |
| causal | Health_and_Personal_Care | cross | 15 | 0.2667 | 0.1263 | 0.0888 | 0.0315 | 0.410 | 0.452 |
| masked | All_Beauty | cross | 9 | 0.0000 | 0.0000 | 0.0021 | 0.0249 | 0.418 | 0.479 |
| masked | Health_and_Personal_Care | cross | 15 | 0.0000 | 0.0000 | 0.0040 | 0.0651 | 0.350 | 0.382 |
| popular | All_Beauty | single | 9 | 0.0000 | 0.0000 | 0.0056 | 0.0062 | 0.114 | 0.129 |
| itemknn | All_Beauty | single | 9 | 0.0000 | 0.0000 | 0.0079 | 0.0492 | 0.181 | 0.214 |
| als | All_Beauty | single | 9 | 0.0000 | 0.0000 | 0.0076 | 0.0529 | 0.271 | 0.295 |
| causal | All_Beauty | single | 9 | 0.1111 | 0.0351 | 0.0175 | 0.0230 | 0.453 | 0.527 |
| masked | All_Beauty | single | 9 | 0.0000 | 0.0000 | 0.0025 | 0.0305 | 0.439 | 0.491 |
| popular | Health_and_Personal_Care | single | 15 | 0.3333 | 0.1013 | 0.0417 | 0.0119 | 0.063 | 0.087 |
| itemknn | Health_and_Personal_Care | single | 15 | 0.0000 | 0.0000 | 0.0020 | 0.1226 | 0.128 | 0.152 |
| als | Health_and_Personal_Care | single | 15 | 0.0000 | 0.0000 | 0.0038 | 0.1247 | 0.222 | 0.242 |
| causal | Health_and_Personal_Care | single | 15 | 0.0000 | 0.0000 | 0.0121 | 0.0434 | 0.399 | 0.436 |
| masked | Health_and_Personal_Care | single | 15 | 0.0000 | 0.0000 | 0.0030 | 0.0521 | 0.357 | 0.378 |

MRR uses the complete candidate ranking. Recall and hit rate coincide for a single relevant target. Latency includes scoring and deterministic full-catalog ranking after one warm-up per domain; it excludes HTTP and database overhead. Values are hardware-specific.

`freeze.json` records selected hyperparameters, epoch losses, validation metrics, random seed, runtime versions, source hashes and artifact checksums. `validation.json` includes every candidate, including candidates that were not selected. No test metric was used for selection.

The source hashes in the frozen run identify the ML implementation; API and documentation changes do not change the trained models.
See [source provenance](source_revision.json) for the frozen source hashes and any independently verified historical revision.

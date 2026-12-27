# GPU experiment interpretation

The final cohort contains 93 users: 52 All Beauty and 41 Health and Personal Care. None belong to the 24 previously inspected CPU test profiles. Each algorithm/history condition uses these same targets and domain catalogs.

| Model | Cross Recall@10 | Single Recall@10 | Cross NDCG@10 | Single NDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| popular | 0.0645 | 0.0645 | 0.0320 | 0.0320 |
| itemknn | 0.0000 | 0.0108 | 0.0000 | 0.0032 |
| als | 0.0430 | 0.0108 | 0.0194 | 0.0046 |
| causal | 0.0860 | 0.0538 | 0.0377 | 0.0203 |
| masked | 0.0323 | 0.0538 | 0.0152 | 0.0265 |

The cross-domain causal model records 8 top-10 hits out of 93, compared with 6 for popularity. The masked model has fewer hits with cross-domain history (3) than with single-domain history (5). These small differences do not establish a general cross-domain benefit. All Beauty remains particularly sparse; only one model family records a hit there. Negative outcomes are retained.

The larger cohort, catalog, dimensions and exclusion plan differ from the CPU development run. Their quality values are not a controlled CPU-versus-GPU comparison, and no training-speedup claim is made.

The 21 candidate fits took 237.967 measured seconds in total, including epoch validation inside Transformer fits and excluding acquisition/preprocessing and final testing. Twelve Transformer candidates trained on CUDA with AMP; nine classical candidates trained on CPU. Peak PyTorch CUDA tensor allocation across fits was 106.038 MiB. This excludes driver/context memory outside the allocator.

Final inference also uses CUDA for Transformer rows and CPU for classical rows. Each metric row records its inference device. Do not equate the offline CUDA latency with API serving latency: the API loads these weights on CPU by default.

The CUDA attention backend warned that memory-efficient backward can be nondeterministic. Seed 42 and all source/environment/artifact checksums are recorded, but bitwise-identical retraining is not promised. This is one seed and a filtered warm-catalog population; independent temporal and multi-seed replications remain future work.

## Selected candidates

| Scope | Model | Learning rate | Epochs executed | Peak CUDA tensors MiB |
| --- | --- | ---: | ---: | ---: |
| cross / both domains | causal | 0.001 | 16 | 105.113 |
| cross / both domains | masked | 0.003 | 7 | 98.395 |
| single / All_Beauty | causal | 0.003 | 10 | 105.113 |
| single / All_Beauty | masked | 0.003 | 21 | 98.101 |
| single / Health_and_Personal_Care | causal | 0.003 | 5 | 106.038 |
| single / Health_and_Personal_Care | masked | 0.003 | 5 | 97.353 |

See [full per-domain results](README.md), [predeclared protocol](protocol.json), [CUDA hardware verification](hardware.json), [source provenance](source_revision.json), and [reproduction instructions](../../docs/gpu.md).

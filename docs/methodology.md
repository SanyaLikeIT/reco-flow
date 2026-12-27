# Experimental methodology

## Population and chronology

The official, deduplicated 0-core pure-ID category exports retain user IDs, parent ASINs, ratings and millisecond review timestamps. The download manifest records source URLs, compressed sizes and SHA-256 hashes. Acquisition requires no execution of remote dataset code.

All Beauty and Health and Personal Care have 34,038 shared users over the complete files and 23,163 shared users before the training cutoff. Inspection found zero shared parent ASINs and zero identical user-ASIN-timestamp review keys across these two category files. Items are namespaced by domain to make mappings explicit.

The default UTC boundaries are:

- Training: timestamp strictly before 2021-01-01.
- Validation: 2021-01-01 inclusive to 2022-01-01 exclusive.
- Test: 2022-01-01 inclusive onward.

Global boundaries prevent training on another user's future interactions. The full public files are streamed in chunks into SQLite. Missing identifiers, invalid ratings and invalid timestamps are removed; repeated user-item-domain reviews retain their earliest timestamp. In the CPU development configuration, eligible users have at least three pre-cutoff reviews, and up to 10,000 users are selected by seeded SHA-256 order. Every selected user's available history is acquired before filtering.

User and item filtering reaches a fixed point using training rows only (minimum three user interactions and two item interactions in the development configuration). The final vocabulary is derived exclusively from the retained training rows. The resulting cohort contains 2,063 users, 2,528 items, 11,130 training rows, 414 validation rows and 33 test rows. Training histories span both domains for 1,419 retained users.

This is a selected, warm-catalog, active-user cohort. Most initially selected rows are removed by train-only filtering. Cold items and users are outside the evaluated population. Do not interpret these results as all-user or cold-start performance.

## Queries and fair comparison

Choose the earliest retained target in each evaluation period for each user. Histories contain only timestamps strictly earlier than the target. For testing, observed validation-period events may appear in context, but they never enter model fitting. Seeded ordering caps evaluation at 300 users for the CPU study and 2,000 for the CUDA study. Users without prior target-domain history are excluded identically in both conditions.

The CPU validation cohort has 223 queries. Its final test cohort has 24 (9 All Beauty, 15 Health and Personal Care). A fixed target-domain catalog and identical targets are shared across every model and history condition. Previously observed items are excluded. There is no negative sampling, no future vocabulary expansion and no per-user leave-last-out training leakage.

Cross-domain models train on both domains and receive both histories. Single-domain models are fitted separately on the target domain and receive only that domain's context. Target-domain restriction at ranking isolates the effect of history; unrestricted serving across both domains is an additional application capability.

## Models

- Popularity counts training interactions.
- ItemKNN uses cosine similarity of binary user-item vectors, retaining only the top configured neighbors per item. Sparse row blocks bound intermediate memory.
- Implicit ALS alternates regularized confidence-weighted least-squares updates. User vectors are inferred from the query history, so unseen operational profiles do not require retraining item factors.
- Causal prediction trains on prefixes with a strictly upper-triangular attention mask and a next-item target outside the input.
- Masked prediction uses bidirectional attention, seeded 80/10/10 corruption and loss only at selected real tokens. Inference appends a mask token to the observed history.

The Transformers combine item, position and domain embeddings, padding masks, pre-normalized encoder layers and tied item output weights. They are understandable adaptations inspired by SASRec and BERT4Rec, not claims of architecture-exact reproduction. They use full item-softmax training. Only supervised positions are projected onto the output vocabulary to reduce memory.

## Selection, reproducibility and metrics

Seed 42 controls sampling, initialization, shuffling and masks. The development run compares Transformer learning rates 0.001 and 0.003, with up to five epochs and patience two. Validation NDCG@10 selects the checkpoint and learning rate for each model/scope. Classical hyperparameters remain fixed and are recorded. The selected 15 models represent five algorithms across one cross-domain and two single-domain scopes.

`recoflow validate` writes all candidate results and an immutable freeze manifest. `recoflow test --run ...` checks data, catalog, model and ML-source hashes, then records final results once. Existing test results cannot be overwritten by this command. Further experimental runs require a fresh output directory and must not use this test set for tuning.

Recall@K, NDCG@K, single-target hit rate, complete-ranking MRR, catalog coverage, warm inference p50 and p95 are recorded. Ties are ordered by item ID. Coverage is the union of top-K predictions divided by the domain catalog size. Latency includes scoring and ranking, excludes API/database work and uses one warm-up per model/domain. It is not a GPU benchmark.

The CPU development run used Python 3.14.10, PyTorch 2.16.0+cpu, two Torch CPU threads and no CUDA device. Detailed versions, parameters, training losses and checksums are in [the frozen report](../reports/dev/freeze.json). Seeds improve reproducibility; GPU bitwise equivalence across platforms is not promised.

The small held-out population, one seed, strong activity filtering and temporal drift limit conclusions. Negative results are retained.

The measured ML source is independently verified against [commit 10bc834](https://github.com/SanyaLikeIT/reco-flow/commit/10bc834afc0b26705e4f332e0ab748440162f92e). A subsequent preprocessing fix handles an empty training core; regenerating the real cohort after that fix produced identical interaction and catalog hashes. Historical final-test measurements are preserved, and no model was retuned on those test results. See [source provenance](../reports/dev/source_revision.json).

## Larger CUDA follow-up

The later run uses a larger train-only core and explicitly excludes all previously inspected CPU test profiles before fitting. Validation determines checkpoints and learning rates. Final evaluation runs once after the freeze. The resulting 93 test users are disjoint from the earlier 24, within the same historical test period. Each row records its inference device. Transformers evaluate on CUDA and classical models on CPU. [Protocol, restrictions and measured interpretation](../reports/gpu/interpretation.md).

The aggregate metrics weight each domain by its number of eligible test queries. For cross-domain causal prediction the model retrieved one target among 52 All Beauty profiles and seven among 41 Health and Personal Care profiles. Recall@10 is therefore (1 + 7) / 93 = 0.0860. The domain-averaged NDCG values receive the same query weights. See [the full table](../reports/gpu/test_metrics.csv).

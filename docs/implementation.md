# Implementation and verification plan

1. Establish acquisition from the official McAuley Lab 0-core pure-ID exports, measure domain overlap, and implement chronological, train-only preprocessing.
2. Verify full-catalog ranking and three implicit-feedback baselines.
3. Implement causal next-item and bidirectional masked-item Transformers, then run validation before a separate frozen test command.
4. Serve artifacts through FastAPI; persist operational profiles and events in PostgreSQL with an outbox and an idempotent Kafka consumer.
5. Connect a Streamlit comparison interface and implement API, database, event-contract, and browser tests.
6. Supply Docker Compose, lightweight CI, a Postman collection, measured reports, and reproducible documentation.

The initial development environment used Python 3.14 and CPU wheels. Docker was unavailable locally. The real CPU experiment, API and browser scenarios passed. The [full-stack CI run](https://github.com/SanyaLikeIT/reco-flow/actions/runs/51498144016) also passed the real PostgreSQL/Kafka round trip and both browser scenarios.

The later [RTX 4060 CUDA run](gpu.md) used PyTorch 2.16.0+cu135 and 54,533 training interactions. Its final test cohort excluded the previously inspected CPU test profiles. See [the measured report](../reports/gpu/interpretation.md). The optional Kaggle notebook remains unexecuted.

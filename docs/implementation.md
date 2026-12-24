# Implementation and verification plan

1. Establish acquisition from the official McAuley Lab 0-core pure-ID exports, measure domain overlap, and implement chronological, train-only preprocessing.
2. Verify full-catalog ranking and three implicit-feedback baselines.
3. Implement causal next-item and bidirectional masked-item Transformers, then run validation before a separate frozen test command.
4. Serve artifacts through FastAPI; persist operational profiles and events in PostgreSQL with an outbox and an idempotent Kafka consumer.
5. Connect a Streamlit comparison interface and implement API, database, event-contract, and browser tests.
6. Supply Docker Compose, lightweight CI, a Postman collection, measured reports, and reproducible documentation.

Development constraints detected on the implementation machine: Python 3.14, approximately 3 GiB initially available RAM, no Docker executable, and an NVIDIA driver that cannot communicate with the GPU. Use CPU wheels and small development runs; do not claim a GPU run or a successful Compose startup without executing it.

Verification: the real CPU development experiment and local API/browser scenarios passed. The [full-stack CI run](https://github.com/SanyaLikeIT/reco-flow/actions/runs/51498144016) also passed the real PostgreSQL/Kafka round trip and both browser scenarios. See the current workflow badge for later commits. The larger GPU configuration and Kaggle notebook are supplied for reproduction and remain unexecuted.

# RecoFlow

[![CI](https://github.com/SanyaLikeIT/reco-flow/actions/workflows/ci.yml/badge.svg)](https://github.com/SanyaLikeIT/reco-flow/actions/workflows/ci.yml)

A reproducible cross-domain sequential recommendation portfolio project: real review
interactions, five recommendation algorithms, chronological experiments, a FastAPI
backend, a Streamlit comparison interface, PostgreSQL and asynchronous Kafka events.

![Working recommendation comparison interface](docs/images/interface.png)

## Problem and data

Given a user's observed interaction history, rank unseen items in a requested product
domain. Compare histories restricted to that domain with histories spanning both domains.
Reviews are observed interactions, **not verified purchases or clicks**.

Data comes from [McAuley Lab Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)
and its [official deduplicated 0-core pure-ID category exports](https://amazon-reviews-2023.github.io/data_processing/0core.html).
All Beauty and Health and Personal Care contain 1,182,117 total interactions and
34,038 overlapping users (23,163 before the training cutoff). The compressed downloads
total about 36 MiB. URLs and SHA-256 hashes are recorded on acquisition.

Chunks are staged in a disk-backed database. User sampling preserves complete acquired
histories, then user/item filtering and vocabulary construction use training data only.
The development cohort retains 2,063 users, 2,528 items and 11,577 interactions.
ASINs serve as displayed product titles; descriptive metadata is not downloaded.
Raw data, processed histories, local databases, model checkpoints and environments are ignored.

## Architecture

```mermaid
flowchart LR
    Amazon[Official Amazon review ID exports] --> Prepare[Chunked acquisition and train-only preprocessing]
    Prepare --> ML[Five models and chronological evaluation]
    ML --> Artifacts[Frozen model files and aggregate reports]
    UI[Streamlit] --> API[FastAPI]
    Artifacts --> API
    API --> PG[(PostgreSQL profiles, metadata and outbox)]
    PG --> Worker[One event worker]
    Worker --> Kafka[Kafka]
    Kafka --> Worker
    Worker --> PG
```

Operational events remain separate from offline training and evaluation. The worker
uses acknowledged outbox delivery, shared Pydantic contracts, idempotent event storage,
and quarantine for invalid messages. See [event semantics](docs/events.md).

## Models and evaluation

- **Most Popular:** training interaction counts.
- **ItemKNN:** sparse cosine similarity with a bounded neighbor list.
- **Implicit ALS:** confidence-weighted, regularized least squares with history-based user inference.
- **Causal Transformer:** next-item prediction with causal attention.
- **Masked Transformer:** bidirectional masked-item prediction with 80/10/10 corruption.

The Transformers use item, position and domain embeddings, padding/attention masks,
compact configurable layers, early stopping and checkpoints. They are inspired by
SASRec and BERT4Rec, not architecture-exact reproductions. CUDA is detected automatically;
CUDA training enables mixed precision, while small configurations work on CPU.

Global UTC boundaries are 2021-01-01 for training/validation and 2022-01-01 for
validation/test. Validation selects checkpoints and learning rates. A separate command
checks frozen source, data and artifact hashes before evaluating the final test set once.
Every method uses identical per-user targets and full target-domain catalogs with seen
items excluded. See [the complete methodology](docs/methodology.md).

## Verified CUDA execution

The RTX 4060 Laptop GPU is now accessible with NVIDIA 620.85.02 and PyTorch
2.16.0+cu135. Real CUDA forward/backward, AMP optimization and CUDA-to-CPU checkpoint
portability tests passed. The independent CUDA environment is pinned in
`requirements-cuda135.lock`; the CPU environment remains pinned separately.

[GPU reproduction and evaluation protocol](docs/gpu.md) ·
[Measured CUDA hardware check](reports/gpu/hardware.json) ·
[Predeclared larger experiment](reports/gpu/protocol.json)

The larger cohort has 22,708 users, 7,347 items and 54,533 training interactions.
Previously inspected CPU test profiles are excluded before the new final evaluation.
CPU and GPU report quality values use different cohorts and do not measure a hardware-caused
quality improvement. Compare single-domain and cross-domain conditions within each run.

The completed larger experiment uses **93 new test profiles** (52 All Beauty, 41 Health
and Personal Care), with zero overlap with the earlier CPU test cohort. Across 21 candidate
fits, peak allocated CUDA tensors reached 106 MiB. Validation selected 15 models.
The causal cross-domain model achieved Recall@10 = 0.0860 and NDCG@10 = 0.0377 in this run.
The single-seed sample remains small and does not establish a general quality advantage.

[GPU results and interpretation](reports/gpu/interpretation.md) ·
[Full GPU-run metrics](reports/gpu/README.md) ·
[Run summary](reports/gpu/summary.json) ·
[Actual experiment screen](reports/gpu/interface-metrics.png)

## Measured CPU development results

The CPU development experiment used seed 42, two Torch CPU threads, 223 validation
queries and **24 final test queries** (9 All Beauty, 15 Health and Personal Care).
The table aggregates the two domains by query count; all methods share these same queries.

| Model | Cross Recall@10 | Single Recall@10 | Cross NDCG@10 | Single NDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| popular | 0.2083 | 0.2083 | 0.0633 | 0.0633 |
| itemknn | 0.0417 | 0.0000 | 0.0263 | 0.0000 |
| als | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| causal | 0.1667 | 0.0417 | 0.0790 | 0.0131 |
| masked | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

Popularity has the highest aggregate Recall@10; the cross-domain causal model has
higher aggregate NDCG@10 in this small run. Cross-domain benefits differ by model and
domain. These measurements do **not** establish a general quality improvement: the cohort
is small, heavily filtered, warm-catalog only, and uses one seed. Negative results are retained.

[Per-domain metrics, latency and coverage](reports/dev/README.md) ·
[All validation candidates](reports/dev/validation.json) ·
[Frozen parameters, versions and hashes](reports/dev/freeze.json) ·
[Dataset statistics](reports/dev/statistics.json)

![Measured cross-domain and single-domain comparison](reports/dev/comparison.png)

## Install and reproduce

Use Python 3.14 for the recorded environment (the package requires Python 3.12–3.14).
Run commands from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-cpu.lock
pip install -e '.[dev]' --no-deps
recoflow acquire --config configs/dev.yaml
recoflow prepare --config configs/dev.yaml
recoflow validate --config configs/dev.yaml
recoflow test --run artifacts/dev
python scripts/export_report.py
```

Validation compares two Transformer learning rates (0.001 and 0.003), trains up to five
epochs, and saves the best checkpoint for each model/scope. Reusing an existing frozen
output directory is refused; choose a fresh `training.output_dir` for a new run.
Do not tune additional runs against the already inspected final test set.

`configs/experiment.yaml` supplies a larger configuration. Before using it, inspect
the prepared dataset size and the generated `resources.json` memory estimate. The estimate
covers major tensors only. The measured CUDA follow-up used the separate [GPU configuration](configs/gpu.yaml).

For an RTX 4060 Mobile or Kaggle GPU, install the matching PyTorch 2.16 CUDA build from
the [official installation selector](https://pytorch.org/get-started/locally/) before
installing the project, verify `torch.cuda.is_available()`, and retain `device: auto`.
The CPU lockfile is for CPU environments. On the tested RTX 4060 setup, follow the
[CUDA lockfile instructions](docs/gpu.md) and use `configs/gpu.yaml` for the recorded protocol.
[The Kaggle notebook](notebooks/kaggle.ipynb) contains acquisition, preparation, validation
and final-test cells; it is supplied unexecuted and requires Internet and a compatible runtime.
The development run's candidate fits took about 33.4 measured seconds in total on the
implementation machine; downloads, preprocessing and HTTP serving are excluded.

## Run locally without containers

A small local mode uses SQLite and synchronous events. It serves the same real trained
artifacts but does not validate PostgreSQL or Kafka:

```bash
source .venv/bin/activate
recoflow seed --config configs/dev.yaml
uvicorn recoflow.api.app:app --host 127.0.0.1 --port 8000
```

In another terminal:

```bash
source .venv/bin/activate
streamlit run src/recoflow/frontend.py --server.address 127.0.0.1
```

Open [the interface](http://127.0.0.1:8501) and [interactive API docs](http://127.0.0.1:8000/docs).
Choose a supported profile, a domain and up to three models. Compare recommendations,
record an observed interaction, inspect history and view the measured experiment report.

![Measured experiment view](docs/images/metrics.png)

## Docker Compose

Install Docker with Compose separately. First generate real data and artifacts using
the reproduction commands above. Then copy `.env.example` to `.env`, replace the local
database password, and start the application:

```bash
cp .env.example .env
# Edit .env and choose your local development database password.
docker compose config --quiet
docker compose up --build --detach --wait
```

The stack starts PostgreSQL, Kafka in single-node KRaft mode, an idempotent seed job,
FastAPI, the event worker and Streamlit. The seed uses only training reviews; application
readiness checks dataset/catalog consistency. Services bind to localhost. PostgreSQL
uses port 5432, Kafka's host listener 19092, FastAPI 8000 and Streamlit 8501.

```bash
docker compose ps
docker compose logs --follow api worker
# Stop while preserving PostgreSQL and Kafka volumes:
docker compose down
```

`PREPARED_DIR`, `ARTIFACT_DIR` and `CONFIG_PATH` select a different consistent model run.
Use a separate database/Compose project when changing datasets. Seeding refuses to mix
incompatible offline data with existing operational events. This is a local portfolio stack,
not a production deployment.

## API examples

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/ready
curl http://127.0.0.1:8000/models
curl http://127.0.0.1:8000/users
curl http://127.0.0.1:8000/evaluations
```

Take a supported ID from `/users`:

```bash
curl --get http://127.0.0.1:8000/recommendations \
  --data-urlencode 'user_id=YOUR_SUPPORTED_USER_ID' \
  --data-urlencode 'model=cross:causal' \
  --data-urlencode 'domain=All_Beauty' \
  --data-urlencode 'k=5'
```

`GET /users/{user_id}/history`, `GET /items`, `GET /domains` and `GET /metrics` expose
history, metadata and basic operational counters. `POST /interactions` validates a
versioned event and returns 202 (`recorded`, `queued` or `duplicate`). The Postman
collection demonstrates recording and replay with the same event ID and timestamp.
Unknown profiles/models return 404, conflicting IDs return 409, invalid inputs return
422, and unavailable artifacts/database state return 503. `/openapi.json` is generated
from the real application.

## Tests and CI

```bash
ruff check src tests scripts
ruff format --check src tests scripts
pytest -m 'not ui and not integration' --alluredir=allure-results
UI_BASE_URL=http://127.0.0.1:8501 pytest -m ui --alluredir=allure-results
```

The unit/API suite covers preprocessing, chronological splits, leakage regressions,
metrics, baselines, Transformer inputs/masks/objectives, frozen artifact integrity,
request/response validation, database seeding, outbox acknowledgements and consumer
idempotency. Browser tests cover comparisons, recording, domains, history and measured
metrics. Live infrastructure tests require a running Compose stack; see [QA commands,
manual cases, smoke checks and a resolved bug report](docs/qa.md).

GitHub Actions uses tiny deterministic **synthetic fixtures**, CPU-only training and
real service containers. It lints, runs the unit/API suite, builds and starts the Compose
stack, checks PostgreSQL/Kafka delivery and quarantine, then runs Playwright. It does
not download Amazon data or run expensive GPU training. CI fixture measurements are
kept separate from the real-data reports.

## Repository map

```text
src/recoflow/       data, metrics, models, training, artifacts and CLI
src/recoflow/api/   FastAPI, operational schema, seeding and event worker
configs/           development and larger experiment parameters
scripts/           synthetic CI fixtures and aggregate report export
tests/             unit, API, browser and live stack tests
reports/dev/       measured real-data statistics and aggregate metrics
docs/              methodology, events, QA and real screenshots
notebooks/         unexecuted Kaggle reproduction notebook
postman/           positive, negative and idempotent API requests
```

## Verification limits

The original development run and local API/browser scenarios used CPU and SQLite.
After a reboot synchronized the installed kernel and NVIDIA driver, real CUDA execution
and AMP/checkpoint tests passed on the RTX 4060 Laptop GPU. The machine still has no
Docker executable. The [first full-stack CI run](https://github.com/SanyaLikeIT/reco-flow/actions/runs/51498144016)
successfully built and started Compose, verified PostgreSQL/Kafka delivery and duplicate
processing, and passed both browser scenarios. The badge shows the latest commit status. Local Compose startup, Kaggle execution and production deployment have not been performed.
The CUDA verification is recorded separately from the original CPU experiment.
The CPU and CUDA studies have 24 and 93 test queries respectively. Both cohorts are too small for strong statistical conclusions.

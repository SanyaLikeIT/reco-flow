# RecoFlow

Cross-domain sequential recommendation on real Amazon Reviews 2023 interactions.
The implementation compares popularity, ItemKNN, implicit ALS, and compact causal
and masked-item Transformers. Reviews are observed interactions, not verified purchases.

## Development setup

Use Python 3.14 and a project-local virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -e '.[dev]'
recoflow acquire --config configs/dev.yaml
recoflow prepare --config configs/dev.yaml
pytest -q --alluredir=allure-results
ruff check src tests
```

The two default categories are All Beauty and Health and Personal Care. Downloads
come from the [official McAuley Lab 0-core pure-ID exports](https://amazon-reviews-2023.github.io/data_processing/0core.html),
associated with [Amazon Reviews 2023 on Hugging Face](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023).
The compressed files total approximately 36 MiB. Complete selected user histories
are read in chunks through a disk-backed staging database. User eligibility, sampling,
catalog filtering, and vocabulary construction use only the training period.

Raw data, processed interactions, checkpoints, and local environments are ignored.
Statistics, acquisition hashes, and an exploration figure are generated under
`data/processed/`. See [the implementation plan](docs/implementation.md).

## Evaluation protocol

The default global cutoffs are January 1, 2021 and January 1, 2022 (UTC). Training
precedes both evaluation periods. Validation selects checkpoints and learning rates;
final testing is a separate command operating on frozen, checksummed artifacts.
All methods use the same per-user targets, exclude previously observed items,
and rank the full eligible catalog within the target domain. Single-domain models
see only histories from that domain; cross-domain models see both domains.

```bash
recoflow validate --config configs/dev.yaml
recoflow test --run artifacts/dev
```

The Transformers are inspired by SASRec and BERT4Rec; they are not exact reproductions.
The development configuration fits consumer hardware and CPU smoke checks. The larger
configuration is `configs/experiment.yaml`. Experimental results and application
instructions will be documented after their respective stages are actually verified.

# Reproducing the RTX 4060 experiment

## Verified hardware and environment

The local RTX 4060 Laptop GPU is accessible after rebooting into kernel 7.3.9-arch1-1 with NVIDIA driver 620.85.02. The previous kernel module was 620.70.06 while the installed libraries were 620.85.02. No driver installation or system configuration change was performed by the project.

`reports/gpu/hardware.json` records an actual CUDA matrix multiplication and backward pass: both the result and gradient reside on `cuda:0` and are finite. The environment is Python 3.14.10, PyTorch 2.16.0+cu135 and CUDA runtime 13.5. CUDA reports approximately 7,857 MiB of addressable VRAM. The CUDA libraries are installed inside the project virtual environment; a system CUDA Toolkit installation is unnecessary for these prebuilt PyTorch operations.

```bash
nvidia-smi
python3 -m venv .venv-gpu
.venv-gpu/bin/python -m pip install -r requirements-cuda135.lock
.venv-gpu/bin/python -m pip install -e '.[dev]' --no-deps
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv-gpu/bin/python scripts/check_cuda.py
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv-gpu/bin/pytest -m cuda
```

The CPU environment and `requirements-cpu.lock` remain separate. Use the CUDA lockfile only on compatible NVIDIA machines. The local installation reused previously downloaded, version-pinned wheels when PyPI timed out; no package versions were substituted.

## Predeclared evaluation protocol

The larger cohort is selected using pre-2021 interactions only: up to 60,000 users, minimum two training interactions per user and three per item, iterated to a stable training core. This retains 22,708 users, 7,347 items and 54,533 training interactions. The global validation and test boundaries remain 2021-01-01 and 2022-01-01 UTC.

The 24 previously inspected CPU test profiles are excluded from the new final test cohort before fitting. `scripts/prepare_gpu.py` derives their identities from the exact published CPU data and freeze manifest. The exclusion list stays under ignored `data/`, while its checksum and count are frozen with the model run. Changing it after validation prevents final testing. This is a new-user holdout relative to the previous test cohort, within the same historical period; it is not an independent time-period replication or a cold-start evaluation.

All five model families and both history modes use the same query identities and target-domain candidate catalogs. Transformer learning rates 0.001 and 0.003 are selected by validation NDCG, with at most 30 epochs and patience four. Other hyperparameters are declared in `configs/gpu.yaml`. The single-seed study remains exploratory.

The protocol is recorded before fitting in `reports/gpu/protocol.json`. The original CPU measurements remain unchanged in `reports/dev/`.

```bash
# Reproduce the original processed cohort first; training the CPU models is optional.
.venv/bin/recoflow acquire --config configs/dev.yaml
.venv/bin/recoflow prepare --config configs/dev.yaml
.venv-gpu/bin/python scripts/prepare_gpu.py --config configs/gpu.yaml

OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  .venv-gpu/bin/recoflow validate --config configs/gpu.yaml

# Only after validation has frozen the configuration and selected checkpoints:
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  .venv-gpu/bin/recoflow test --run artifacts/gpu

.venv-gpu/bin/python scripts/export_report.py \
  --run artifacts/gpu --prepared data/processed-gpu --output artifacts/gpu/report
```

For a reproduction, keep the exported files in a fresh directory. The exporter checks the test digest, selected validation records, interactions and catalog before copying the aggregates. It refuses to mix a new freeze with existing source provenance. The published reports in `reports/gpu` describe the original frozen run. Reuse those results when reviewing the study. Choose a new training output directory for an independent run.

## Device and memory reporting

Transformers train with CUDA mixed precision and evaluate on CUDA in this configuration. Classical models run on CPU. Every result explicitly records the inference device; candidate records also include training device and peak CUDA tensor allocation. This peak measures the PyTorch allocator, including validation within the fit, and excludes driver memory outside that allocator. A major-tensor estimate is written before fitting; it is not a prediction of total process memory.

Final evaluation honors the configured device after checkpoint loading. The API intentionally loads checkpoints on CPU by default, regardless of training device. CUDA-to-CPU portability is covered by the real GPU test; API latency therefore must not be equated with offline CUDA timing.

To serve the larger models without changing the existing operational database:

```bash
export ARTIFACT_DIR=artifacts/gpu
export PREPARED_DIR=data/processed-gpu
export DATABASE_URL=sqlite:///data/gpu-app.db
.venv/bin/recoflow seed --config configs/gpu.yaml
.venv/bin/uvicorn recoflow.api.app:app --host 127.0.0.1 --port 8000
```

The regular Streamlit client can connect to this backend. Its metrics table shows the recorded offline inference device when the report provides it. GPU execution alone does not establish a quality or latency advantage; interpret the measured results and cohort restrictions directly.

The CUDA attention backend reported a nondeterministic memory-efficient backward algorithm while deterministic algorithms were requested in warning mode. Seeds, versions, checkpoints and source hashes are recorded, but a bitwise-identical retraining run is not claimed. CPU and GPU report quality values are not a controlled hardware comparison: their cohorts, catalogs and model dimensions differ. Compare history conditions within a run.

## Measured outcome

The frozen run selected 15 models from 21 candidates using 385 validation queries. Final evaluation contains 93 profiles (52 All Beauty, 41 Health and Personal Care), with zero user overlap with the earlier CPU test cohort. Candidate fits took 237.967 seconds in total, and peak allocated CUDA tensors reached 106.038 MiB. Transformer training and offline inference used CUDA; classical models and API serving used CPU.

The cross-domain causal model records 8 top-10 hits, compared with 6 for popularity; the masked model records 3 cross-domain hits versus 5 single-domain hits. These are exploratory observations, not a statistically established general advantage. See [the complete interpretation](../reports/gpu/interpretation.md) and [all per-domain metrics](../reports/gpu/README.md).

The original run passed 27 unit/API tests. The follow-up passed 31 including regression checks and both real CUDA AMP/checkpoint tests. Two browser scenarios and direct HTTP inference checks for both Transformer objectives also passed against the actual trained GPU artifacts served on CPU.

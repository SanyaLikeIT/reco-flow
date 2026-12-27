# QA guide

## Automated layers

```bash
ruff check src tests scripts
ruff format --check src tests scripts
pytest -m 'not ui and not integration' --alluredir=allure-results
UI_BASE_URL=http://127.0.0.1:8501 pytest -m ui --alluredir=allure-results
STACK_API_URL=http://127.0.0.1:8000 \
  INTEGRATION_DATABASE_URL="$DATABASE_URL" \
  INTEGRATION_KAFKA_BOOTSTRAP_SERVERS=127.0.0.1:19092 \
  pytest -m integration --alluredir=allure-results
```

Use a host-accessible PostgreSQL URL for the integration test. Install Chromium with `playwright install chromium` or set `CHROMIUM_PATH` to an existing executable. Unit/API tests use small deterministic fixtures, temporary SQLite databases and acknowledged/unacknowledged producer stubs. The live stack test exercises actual PostgreSQL and Kafka; the browser tests exercise actual HTTP and Streamlit. Skipped live tests are not evidence of infrastructure validation.

Allure-compatible files are written to `allure-results/`; the Allure CLI is optional (`allure serve allure-results`). JUnit is also available through pytest's `--junitxml` option. FastAPI generates `/docs` and `/openapi.json`. Import `postman/RecoFlow.postman_collection.json` and set `base_url` for exploratory API checks.

The supplied Postman collection was statically validated against the official v2.1 draft-07 schema. Newman execution was not performed: automatic approval review rejected downloading and running the external npm package outside the sandbox. API behavior was independently verified by pytest, Playwright and the live CI stack.

## Manual cases

| ID | Scenario | Expected result |
| --- | --- | --- |
| DATA-01 | Include malformed IDs, ratings, timestamps or duplicate reviews | Invalid rows removed; earliest repeated review retained |
| DATA-02 | Add future-only users/items | Training sample and vocabulary remain unchanged |
| DATA-03 | User filtering removes all training support for a held-out item | Item absent from final catalog |
| ML-01 | Compare single/cross models | Same targets and target-domain candidate catalog |
| ML-02 | Alter a frozen weight file | Final test and serving readiness refuse it |
| API-01 | Request a supported profile and model | Finite scored, unseen items; valid response schema |
| API-02 | Unknown user/model or incompatible domain | HTTP 404 or 422 as documented |
| API-03 | K=0, unsupported event, naive/future timestamp | HTTP 422 |
| EVENT-01 | Submit the same event twice | One recorded event; second response is duplicate |
| EVENT-02 | Reuse an ID with different content | HTTP 409 |
| EVENT-03 | Stop broker delivery | Outbox remains unpublished; no false acknowledgement |
| EVENT-04 | Deliver malformed Kafka JSON | Quarantined; consumer continues |
| UI-01 | Select profile and two models, generate recommendations | Two model columns with ASINs, domains and scores |
| UI-02 | Change domain | Results regenerate for the selected domain |
| UI-03 | Record a recommended item and refresh history | New application event appears after processing |
| UI-04 | Open Experiments | Actual report phase, metrics and query counts displayed |

## Smoke checklist

- Download/prepare the development data; inspect generated statistics and manifest.
- Validate models, freeze configuration, then run final testing separately.
- Seed operational profiles; confirm `/health`, `/ready`, `/models`, `/users`, `/domains` and `/items`.
- Generate a recommendation and verify no previously observed item appears.
- Record an event, replay it, then check history and `/metrics` outbox depth.
- Exercise comparison, domain filtering, history and measured metrics in the browser.
- For Compose, confirm all services are healthy and run the live stack test.
- Review logs for application errors; preserve data volumes when stopping a development stack.

## Example resolved bug report

**Title:** A held-out-only item survives removal of its training users.

**Environment:** Deterministic preprocessing fixture, training-only user/item thresholds.

**Reproduction:** Two low-activity users provide an item's only initial training support. Item filtering removes their other items; user filtering then removes those users. A retained user's validation row still refers to the first item.

**Expected:** The final catalog contains only items supported by retained training interactions.

**Observed during implementation review:** A single filtering pass could retain the validation item after removing all its training support.

**Resolution:** Apply training-only user/item filtering to a fixed point and build the vocabulary from final training rows. The regression is covered by `test_user_filter_cannot_leave_heldout_only_items_in_catalog`. No published result uses the earlier filtering behavior.

## CUDA verification

`CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv-gpu/bin/pytest -m cuda` exercises real AMP forward/backward, an optimizer update and CUDA-to-CPU checkpoint portability for both Transformer objectives. These two tests are explicitly skipped in CPU-only CI. The original CUDA environment passed 27 unit/API tests. With report regression coverage the suite passed 31 on CUDA and 29 on CPU, with two hardware-only skips on CPU. Two Playwright scenarios passed against the trained GPU artifacts served on CPU. [Measured verification](../reports/gpu/verification.json).

## Report integrity

Run `.venv/bin/pytest -q tests/test_reports.py tests/test_api.py` without downloaded data. The tests check the predeclared configuration, model selection on validation, recorded cohort counts, device labels, CSV parity and weighted metrics. A mismatched test report fails before export. After a backend starts, replacing both the freeze and test files cannot attach the new results to the loaded models. The evaluations endpoint returns 503 on a mismatch. Restart the backend after switching runs.

The public files contain counts and digests only for the test cohorts. The local verification also reconstructed both cohorts from the hash-checked prepared data and compared their profile sets. No identifiers are needed in the public report.

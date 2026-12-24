"""Prepare a larger training-only cohort and exclude the previously inspected test users."""

import argparse
import json
from pathlib import Path

from recoflow.config import Config, load_config
from recoflow.data import digest_file, load_prepared, prepare
from recoflow.evaluation import queries


def prepare_gpu(config: Config, prior_report: Path) -> dict:
    frozen = json.loads(prior_report.read_text())
    previous = Config.model_validate(frozen["config"])
    prepared = previous.data.output_dir
    if digest_file(prepared / "interactions.csv") != frozen["data_sha256"]:
        raise ValueError(
            "Previous CPU data does not match the published report; reproduce configs/dev.yaml first"
        )
    frame, _ = load_prepared(prepared)
    old_cases = queries(frame, "test", previous.training.max_eval_users, previous.seed)
    path = config.data.test_exclude_users_file
    if path is None:
        raise ValueError("GPU configuration must declare test_exclude_users_file")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "user_ids": sorted({case["user_id"] for case in old_cases}),
        "source_freeze_sha256": digest_file(prior_report),
        "purpose": "Exclude previously inspected CPU test profiles before fitting or inspecting the new test cohort",
    }
    if path.exists() and json.loads(path.read_text()) != payload:
        raise ValueError("A different test exclusion plan already exists")
    path.write_text(json.dumps(payload, indent=2) + "\n")
    report = prepare(config)
    print(
        json.dumps(
            {"excluded_previous_test_users": len(payload["user_ids"]), "training_cohort": report},
            indent=2,
        )
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/gpu.yaml")
    parser.add_argument("--prior-report", type=Path, default=Path("reports/dev/freeze.json"))
    args = parser.parse_args()
    prepare_gpu(load_config(args.config), args.prior_report)

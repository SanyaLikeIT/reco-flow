"""Create explicitly synthetic CI artifacts, isolated from real development data."""

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from recoflow.config import Config
from recoflow.experiment import run_test, run_validation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", type=Path, default=Path("data/ci"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/ci"))
    args = parser.parse_args()
    if args.prepared.exists() or args.artifacts.exists():
        raise SystemExit("Fixture paths already exist; choose new paths rather than overwrite data")
    args.prepared.mkdir(parents=True)
    domains = ["All_Beauty", "Health_and_Personal_Care"]
    items = [
        {
            "item_id": i,
            "parent_asin": f"FIXTURE{i:04}",
            "domain": domains[(i - 1) // 12],
            "title": f"Synthetic fixture item {i}",
        }
        for i in range(1, 25)
    ]
    rows = []
    for user in range(48):
        for step in range(10):
            item = (user + step * 5) % 24 + 1
            phase = "train" if step < 6 else "validation" if step < 8 else "test"
            base = (
                1500000000000
                if phase == "train"
                else 1620000000000
                if phase == "validation"
                else 1650000000000
            )
            rows.append(
                {
                    "user_id": f"user_{user:016x}",
                    "parent_asin": items[item - 1]["parent_asin"],
                    "domain": items[item - 1]["domain"],
                    "item_id": item,
                    "timestamp": base + step * 1000,
                    "rating": 5.0,
                    "split": phase,
                }
            )
    pd.DataFrame(rows).to_csv(args.prepared / "interactions.csv", index=False)
    (args.prepared / "items.json").write_text(json.dumps(items, indent=2))
    config = Config.model_validate(
        {
            "seed": 42,
            "data": {
                "domains": domains,
                "output_dir": str(args.prepared),
                "train_before": "2021-01-01",
                "test_from": "2022-01-01",
            },
            "training": {
                "output_dir": str(args.artifacts),
                "models": ["popular", "itemknn", "als", "causal", "masked"],
                "dimension": 8,
                "heads": 2,
                "epochs": 1,
                "patience": 1,
                "max_length": 8,
                "batch_size": 16,
                "als_iterations": 2,
                "neural_learning_rates": [0.001],
                "k": 5,
            },
        }
    )
    (args.prepared / "config.yaml").write_text(yaml.safe_dump(config.model_dump(mode="json")))
    run_validation(config)
    run_test(args.artifacts)
    (args.artifacts / "SYNTHETIC_FIXTURE.txt").write_text(
        "Synthetic deterministic CI data; never use these metrics as research results.\n"
    )


if __name__ == "__main__":
    main()

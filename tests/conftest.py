"""Deterministic fixtures, never represented as research results."""

import pandas as pd
import pytest

from recoflow.config import Config


@pytest.fixture
def tiny_frame():
    rows = []
    for user in range(12):
        for step in range(8):
            item = (user + step) % 8 + 1
            rows.append(
                {
                    "user_id": f"user_{user:016x}",
                    "parent_asin": f"ASIN{item}",
                    "domain": "All_Beauty" if item <= 4 else "Health_and_Personal_Care",
                    "item_id": item,
                    "timestamp": 1500000000000 + step * 1000,
                    "rating": 5.0,
                    "split": "train",
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def tiny_config(tmp_path):
    return Config.model_validate(
        {
            "seed": 42,
            "data": {
                "domains": ["All_Beauty", "Health_and_Personal_Care"],
                "raw_dir": str(tmp_path / "raw"),
                "output_dir": str(tmp_path / "processed"),
                "max_users": 100,
                "chunk_size": 2,
                "train_before": "2021-01-01",
                "test_from": "2022-01-01",
                "min_item_interactions": 1,
            },
            "training": {
                "output_dir": str(tmp_path / "run"),
                "models": ["popular", "itemknn", "als", "causal", "masked"],
                "epochs": 2,
                "patience": 1,
                "dimension": 8,
                "heads": 2,
                "batch_size": 8,
                "max_length": 8,
                "als_iterations": 2,
            },
        }
    )

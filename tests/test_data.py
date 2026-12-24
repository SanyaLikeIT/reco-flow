import gzip

import pandas as pd
import pytest
from pydantic import ValidationError

from recoflow.config import Config
from recoflow.data import normalize, prepare, split, stable_key


def test_quality_validation_and_fractional_timestamps():
    raw = pd.DataFrame(
        {
            "user_id": [" u ", "", "x", "y", None],
            "parent_asin": ["i"] * 5,
            "timestamp": [1000, 1000, 1.5, 2000, 1000],
            "rating": [5, 5, 5, 6, 5],
        }
    )
    cleaned = normalize(raw, "beauty")
    assert cleaned.user_id.tolist() == ["u"]
    assert cleaned.domain.tolist() == ["beauty"]
    with pytest.raises(ValueError, match="Missing columns"):
        normalize(raw.drop(columns="timestamp"), "beauty")


def test_strict_global_split_boundaries():
    frame = pd.DataFrame(
        {
            "user_id": ["a"] * 4,
            "parent_asin": ["i"] * 4,
            "domain": ["d"] * 4,
            "timestamp": [21, 9, 20, 10],
        }
    )
    result = split(frame, 10, 20)
    assert result.timestamp.tolist() == [9, 10, 20, 21]
    assert result.split.tolist() == ["train", "validation", "test", "test"]


def write_sources(config, extra_future=False):
    config.data.raw_dir.mkdir(exist_ok=True)
    for domain in config.data.domains:
        rows = [
            {"user_id": "alice", "parent_asin": "one", "rating": 5, "timestamp": 1500000000000},
            {"user_id": "alice", "parent_asin": "two", "rating": 4, "timestamp": 1500000001000},
            {"user_id": "alice", "parent_asin": "one", "rating": 1, "timestamp": 1600000000000},
            {
                "user_id": "future",
                "parent_asin": "future-only",
                "rating": 5,
                "timestamp": 1700000000000,
            },
        ]
        if extra_future:
            rows.extend(
                [
                    {
                        "user_id": "alice",
                        "parent_asin": "new-future",
                        "rating": 5,
                        "timestamp": 1700000000000,
                    }
                ]
                * 3
            )
        with gzip.open(config.data.raw_dir / f"{domain}.csv.gz", "wt") as stream:
            pd.DataFrame(rows).to_csv(stream, index=False)


def test_sampling_deduplication_and_no_future_vocabulary(tiny_config):
    write_sources(tiny_config)
    report = prepare(tiny_config)
    frame = pd.read_csv(tiny_config.data.output_dir / "interactions.csv")
    assert len(frame) == 4
    assert frame.user_id.nunique() == 1
    assert frame.user_id.iloc[0] == "user_" + stable_key("alice", 42)[:16]
    assert set(frame.parent_asin) == {"one", "two"}
    assert set(frame.split) == {"train"}
    assert report["full_cross_domain_users"] == 2
    assert report["train_cross_domain_users"] == 1
    assert frame.loc[frame.parent_asin.eq("one"), "rating"].tolist() == [5, 5]
    write_sources(tiny_config, extra_future=True)
    prepare(tiny_config)
    pd.testing.assert_frame_equal(
        frame, pd.read_csv(tiny_config.data.output_dir / "interactions.csv")
    )


def test_configuration_rejects_reversed_cutoffs(tiny_config):
    data = tiny_config.model_dump(mode="json")
    data["data"]["test_from"] = "2020-01-01"
    with pytest.raises(ValidationError, match="precede"):
        Config.model_validate(data)


def test_user_filter_cannot_leave_heldout_only_items_in_catalog(tiny_config):
    tiny_config.data.raw_dir.mkdir()
    rows = []
    for user, products in [
        ("alice", ["a", "b"]),
        ("bob", ["a", "b"]),
        ("carol", ["x", "y"]),
        ("dave", ["x", "z"]),
    ]:
        rows.extend(
            {"user_id": user, "parent_asin": item, "timestamp": 1500000000000 + step, "rating": 5}
            for step, item in enumerate(products)
        )
    rows.append({"user_id": "alice", "parent_asin": "x", "timestamp": 1620000000000, "rating": 5})
    with gzip.open(tiny_config.data.raw_dir / "All_Beauty.csv.gz", "wt") as stream:
        pd.DataFrame(rows).to_csv(stream, index=False)
    with gzip.open(tiny_config.data.raw_dir / "Health_and_Personal_Care.csv.gz", "wt") as stream:
        pd.DataFrame(
            [
                {
                    "user_id": user,
                    "parent_asin": item,
                    "timestamp": 1500000000100 + step,
                    "rating": 5,
                }
                for user in ["alice", "bob"]
                for step, item in enumerate(["h1", "h2"])
            ]
        ).to_csv(stream, index=False)
    tiny_config.data.min_item_interactions = 2
    prepare(tiny_config)
    result = pd.read_csv(tiny_config.data.output_dir / "interactions.csv")
    assert "x" not in result.parent_asin.tolist()
    assert set(result.item_id) == set(result.loc[result.split.eq("train"), "item_id"])


def test_empty_core_raises_clear_error_after_cascading_user_removal(tiny_config):
    tiny_config.data.raw_dir.mkdir()
    rows = [
        {"user_id": user, "parent_asin": item, "timestamp": 1500000000000 + step, "rating": 5}
        for user, products in [("carol", ["x", "y"]), ("dave", ["x", "z"])]
        for step, item in enumerate(products)
    ]
    for domain in tiny_config.data.domains:
        with gzip.open(tiny_config.data.raw_dir / f"{domain}.csv.gz", "wt") as stream:
            pd.DataFrame(
                rows if domain == "All_Beauty" else [],
                columns=["user_id", "parent_asin", "timestamp", "rating"],
            ).to_csv(stream, index=False)
    tiny_config.data.min_item_interactions = 2
    with pytest.raises(ValueError, match="removed every interaction"):
        prepare(tiny_config)

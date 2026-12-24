import pandas as pd
import pytest

from recoflow.evaluation import queries


def test_queries_include_only_strictly_prior_history_and_identical_eligibility():
    rows = [
        {"user_id": "u", "item_id": 1, "domain": "a", "timestamp": 1, "split": "train"},
        {"user_id": "u", "item_id": 2, "domain": "b", "timestamp": 2, "split": "train"},
        {"user_id": "u", "item_id": 3, "domain": "a", "timestamp": 3, "split": "validation"},
        {"user_id": "u", "item_id": 4, "domain": "a", "timestamp": 4, "split": "test"},
        {"user_id": "u", "item_id": 5, "domain": "a", "timestamp": 4, "split": "test"},
    ]
    frame = pd.DataFrame(rows)
    valid = queries(frame, "validation", 10, 42)[0]
    assert valid["history"] == [1, 2] and valid["single_history"] == [1]
    test = queries(frame, "test", 10, 42)[0]
    assert test["history"] == [1, 2, 3]
    assert test["single_history"] == [1, 3]
    assert test["target"] == 4
    assert queries(frame, "test", 10, 42, exclude_users={"u"}) == []
    with pytest.raises(ValueError):
        queries(frame, "train", 10, 42)

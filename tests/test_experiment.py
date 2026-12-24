import json

import pytest

from recoflow.evaluation import queries
from recoflow.experiment import run_test, run_validation


def test_validation_freeze_final_test_and_artifact_integrity(tiny_frame, tiny_config):
    directory = tiny_config.data.output_dir
    directory.mkdir()
    frame = tiny_frame.copy()
    step = frame.groupby("user_id").cumcount()
    frame.loc[step.between(4, 5), "split"] = "validation"
    frame.loc[step.ge(6), "split"] = "test"
    frame.to_csv(directory / "interactions.csv", index=False)
    items = [
        {
            "item_id": i,
            "domain": "All_Beauty" if i <= 4 else "Health_and_Personal_Care",
            "parent_asin": f"ASIN{i}",
            "title": f"ASIN{i}",
        }
        for i in range(1, 9)
    ]
    (directory / "items.json").write_text(json.dumps(items))
    tiny_config.training.neural_learning_rates = [0.001]
    result = run_validation(tiny_config)
    assert result["test_evaluated"] is False
    assert not (tiny_config.training.output_dir / "test.json").exists()
    with pytest.raises(FileExistsError):
        run_validation(tiny_config)
    frozen = json.loads((tiny_config.training.output_dir / "freeze.json").read_text())
    relative = next(iter(frozen["artifact_sha256"]))
    path = tiny_config.training.output_dir / relative
    original = path.read_bytes()
    path.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="artifact changed"):
        run_test(tiny_config.training.output_dir)
    path.write_bytes(original)
    results = run_test(tiny_config.training.output_dir)
    assert results["test_queries"] > 0
    assert len(results["results"]) == 20
    with pytest.raises(FileExistsError):
        run_test(tiny_config.training.output_dir)


def test_predeclared_test_users_are_excluded_and_plan_cannot_change(tiny_frame, tiny_config):
    directory = tiny_config.data.output_dir
    directory.mkdir()
    frame = tiny_frame.copy()
    step = frame.groupby("user_id").cumcount()
    frame.loc[step.between(4, 5), "split"] = "validation"
    frame.loc[step.ge(6), "split"] = "test"
    frame.to_csv(directory / "interactions.csv", index=False)
    items = [
        {
            "item_id": i,
            "domain": "All_Beauty" if i <= 4 else "Health_and_Personal_Care",
            "parent_asin": f"ASIN{i}",
            "title": f"ASIN{i}",
        }
        for i in range(1, 9)
    ]
    (directory / "items.json").write_text(json.dumps(items))
    original_queries = queries(frame, "test", 100, tiny_config.seed)
    path = directory / "test-exclusions.json"
    plan = {
        "user_ids": [original_queries[0]["user_id"]],
        "source_freeze_sha256": "previous-fixture",
    }
    path.write_text(json.dumps(plan))
    tiny_config.data.test_exclude_users_file = path
    tiny_config.training.models = ["popular"]
    tiny_config.training.history_modes = ["cross"]
    run_validation(tiny_config)
    path.write_text(json.dumps({**plan, "user_ids": []}))
    with pytest.raises(ValueError, match="exclusions changed"):
        run_test(tiny_config.training.output_dir)
    path.write_text(json.dumps(plan))
    report = run_test(tiny_config.training.output_dir)
    assert report["test_queries"] == len(original_queries) - 1
    assert all(row["inference_device"] == "cpu" for row in report["results"])

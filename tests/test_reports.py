"""Public aggregate checks require neither model weights nor Amazon data."""

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from recoflow.data import digest_file
from recoflow.experiment import validation_score

ROOT = Path(__file__).resolve().parents[1]
GPU = ROOT / "reports/gpu"


def read(name):
    return json.loads((GPU / name).read_text())


def test_gpu_report_matches_frozen_protocol():
    frozen, test = read("freeze.json"), read("test.json")
    source, plan = read("source_revision.json"), read("protocol.json")
    summary, candidates = read("summary.json"), read("validation.json")
    assert test["freeze_sha256"] == digest_file(GPU / "freeze.json") == source["freeze_sha256"]
    assert frozen["source_sha256"] == source["source_sha256"]
    assert plan["config_sha256"] == digest_file(ROOT / "configs/gpu.yaml")
    assert plan["config"] == frozen["config"]
    exclusions = frozen["test_exclusions"]
    assert exclusions["source_freeze_sha256"] == digest_file(ROOT / "reports/dev/freeze.json")
    assert exclusions["sha256"] == plan["test_exclusion_sha256"]
    assert exclusions["users"] == source["previous_cpu_test_users"] == 24
    assert summary["test_queries"] == test["test_queries"] == source["new_test_users"] == 93
    assert (
        summary["new_vs_previous_test_user_overlap"]
        == source["test_user_overlap_with_previous_cpu_run"]
        == 0
    )
    assert summary["validation_queries"] == frozen["validation_query_count"]
    assert len(candidates) == 21 and len(frozen["selections"]) == 15
    for selection in frozen["selections"]:
        options = [c for c in candidates if c["id"] == selection["id"]]
        assert selection == max(options, key=lambda c: validation_score(c["validation"], 10))
    for device in ("cpu", "cuda"):
        assert summary[f"{device}_candidate_fits"] == sum(
            c["training_device"] == device for c in candidates
        )
    assert summary["candidate_fit_seconds"] == pytest.approx(
        sum(c["training_seconds"] for c in candidates)
    )
    assert summary["peak_cuda_allocated_mib"] == max(
        c["peak_cuda_allocated_mib"] or 0 for c in candidates
    )


def test_gpu_table_preserves_devices_and_query_weighting():
    rows = read("test.json")["results"]
    with (GPU / "test_metrics.csv").open(newline="") as file:
        csv_rows = list(csv.DictReader(file))
    assert csv_rows == [{k: str(v) for k, v in row.items()} for row in rows]
    assert len(rows) == 20
    counts = {"All_Beauty": 52, "Health_and_Personal_Care": 41}
    for model in read("protocol.json")["config"]["training"]["models"]:
        for mode in ("cross", "single"):
            pair = [r for r in rows if r["model"] == model and r["history_mode"] == mode]
            assert {r["domain"]: r["queries"] for r in pair} == counts
            device = "cuda" if model in {"causal", "masked"} else "cpu"
            assert all(r["inference_device"] == device for r in pair)
            assert all(r["recall@10"] == r["hit_rate@10"] for r in pair)
            if model == "causal" and mode == "cross":
                assert sum(r["queries"] * r["recall@10"] for r in pair) == pytest.approx(8)
                assert round(validation_score(pair, 10), 4) == 0.0377


def test_export_rejects_mixed_runs_before_writing(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    for name in ("test.json", "freeze.json", "validation.json", "resources.json"):
        shutil.copyfile(GPU / name, run / name)
    (run / "test.json").write_text(json.dumps({**read("test.json"), "freeze_sha256": "wrong"}))
    output = tmp_path / "export"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/export_report.py"),
            "--run",
            str(run),
            "--prepared",
            str(GPU),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode != 0 and "Test report does not match" in result.stderr
    assert not output.exists()

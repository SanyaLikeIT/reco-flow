"""Export measured aggregate reports without raw users, interactions, or checkpoints."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def export(run: Path, prepared: Path, output: Path):
    # Bind the test and validation rows to the same frozen model run before writing anything.
    freeze_bytes = (run / "freeze.json").read_bytes()
    freeze_digest = hashlib.sha256(freeze_bytes).hexdigest()
    frozen = json.loads(freeze_bytes)
    test_bytes = (run / "test.json").read_bytes()
    test = json.loads(test_bytes)
    if test.get("freeze_sha256") != freeze_digest:
        raise ValueError("Test report does not match the frozen models")
    validation_bytes = (run / "validation.json").read_bytes()
    candidates = json.loads(validation_bytes)
    if any(selected not in candidates for selected in frozen["selections"]):
        raise ValueError("Validation report does not match the selected candidates")
    for name, field in [("interactions.csv", "data_sha256"), ("items.json", "items_sha256")]:
        with (prepared / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != frozen[field]:
                raise ValueError("Prepared data does not match the frozen run")

    revision_path = output / "source_revision.json"
    previous = json.loads(revision_path.read_text()) if revision_path.exists() else {}
    revision = {"freeze_sha256": freeze_digest, "source_sha256": frozen["source_sha256"]}
    if previous and any(previous.get(key) != value for key, value in revision.items()):
        raise ValueError("Existing report belongs to another run. Choose a new output directory.")
    output.mkdir(parents=True, exist_ok=True)
    (output / "freeze.json").write_bytes(freeze_bytes)
    (output / "test.json").write_bytes(test_bytes)
    (output / "validation.json").write_bytes(validation_bytes)
    shutil.copyfile(run / "resources.json", output / "resources.json")
    for name in ["statistics.json", "exploration.png"]:
        shutil.copyfile(prepared / name, output / name)
    revision_path.write_text(json.dumps({**revision, **previous}, indent=2) + "\n")
    table = pd.DataFrame(test["results"])
    table.to_csv(output / "test_metrics.csv", index=False)
    domains = sorted(table.domain.unique())
    fig, axes = plt.subplots(1, len(domains), figsize=(12, 4), squeeze=False)
    for axis, domain in zip(axes[0], domains, strict=True):
        subset = table[table.domain.eq(domain)]
        subset.pivot(index="model", columns="history_mode", values="ndcg@10").plot.bar(
            ax=axis, color=["#205c48", "#99b7aa"], rot=20
        )
        axis.set_title(
            f"{domain.replace('_', ' ')}\n{int(subset.queries.iloc[0])} final test queries"
        )
        axis.set_ylabel("NDCG@10")
        axis.set_ylim(0, max(0.15, float(subset["ndcg@10"].max()) * 1.15))
    fig.suptitle(f"Measured recommendation run · {test['test_queries']} warm-catalog queries")
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=150)
    plt.close(fig)
    lines = [
        "# Measured recommendation results",
        "",
        "These are measurements from real Amazon Reviews 2023 data, not CI fixtures.",
        f"The frozen test cohort contains {test['test_queries']} queries. A single-seed warm-catalog experiment does not establish a general recommendation-quality improvement.",
        "",
        "| Model | Domain | History | Inference | Queries | Recall@10 | NDCG@10 | MRR | Coverage | p50 ms | p95 ms |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in test["results"]:
        lines.append(
            f"| {row['model']} | {row['domain']} | {row['history_mode']} | {row.get('inference_device', 'not recorded')} | {row['queries']} | {row['recall@10']:.4f} | {row['ndcg@10']:.4f} | {row['mrr']:.4f} | {row['coverage']:.4f} | {row['latency_ms_p50']:.3f} | {row['latency_ms_p95']:.3f} |"
        )
    lines += [
        "",
        "MRR uses the complete candidate ranking. Recall and hit rate coincide for a single relevant target. Latency includes scoring and deterministic full-catalog ranking after one warm-up per domain; it excludes HTTP and database overhead. Values are hardware-specific.",
        "",
        "`freeze.json` records selected hyperparameters, epoch losses, validation metrics, random seed, runtime versions, source hashes and artifact checksums. `validation.json` includes every candidate, including candidates that were not selected. No test metric was used for selection.",
        "",
        "The source hashes in the frozen run identify the ML implementation; API and documentation changes do not change the trained models.",
        "See [source provenance](source_revision.json) for the frozen source hashes and any independently verified historical revision.",
        "",
    ]
    (output / "README.md").write_text("\n".join(lines))
    print(f"Exported {len(table)} aggregate metric rows to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=Path("artifacts/dev"))
    parser.add_argument("--prepared", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, default=Path("reports/dev"))
    args = parser.parse_args()
    export(args.run, args.prepared, args.output)

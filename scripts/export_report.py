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
    output.mkdir(parents=True, exist_ok=True)
    for name in ["freeze.json", "validation.json", "test.json", "resources.json"]:
        shutil.copyfile(run / name, output / name)
    for name in ["statistics.json", "exploration.png"]:
        shutil.copyfile(prepared / name, output / name)
    frozen = json.loads((run / "freeze.json").read_text())
    freeze_digest = hashlib.sha256((run / "freeze.json").read_bytes()).hexdigest()
    revision_path = output / "source_revision.json"
    previous = json.loads(revision_path.read_text()) if revision_path.exists() else {}
    revision = {"freeze_sha256": freeze_digest, "source_sha256": frozen["source_sha256"]}
    if previous.get("freeze_sha256") == freeze_digest:
        revision.update(previous)
    revision_path.write_text(json.dumps(revision, indent=2) + "\n")
    test = json.loads((run / "test.json").read_text())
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

"""Validation selects checkpoints; a separate command evaluates frozen artifacts once."""

import copy
import importlib.metadata
import json
import os
import platform
import time
from datetime import UTC, datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from recoflow.artifacts import load_model, save_model
from recoflow.config import Config
from recoflow.data import digest_file, load_prepared
from recoflow.evaluation import evaluate, queries
from recoflow.models.classical import ALS, ItemKNN, Popular
from recoflow.models.sequential import (
    CausalExamples,
    MaskedExamples,
    NeuralRecommender,
    SequentialTransformer,
    seed_everything,
)


def device_for(requested: str) -> str:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return "cuda" if requested != "cpu" and torch.cuda.is_available() else "cpu"


def validation_score(reports: list[dict], k: int) -> float:
    total = sum(row["queries"] for row in reports)
    return sum(row[f"ndcg@{k}"] * row["queries"] for row in reports) / total if total else 0.0


def fit_neural(frame, items, cases, cfg, objective, mode, learning_rate, seed):
    seed_everything(seed)
    domains = {
        name: index + 1 for index, name in enumerate(sorted({item["domain"] for item in items}))
    }
    parameters = {
        "n_items": len(items),
        "item_domains": [0] + [domains[item["domain"]] for item in items],
        "objective": objective,
        "max_length": cfg.max_length,
        "dimension": cfg.dimension,
        "heads": cfg.heads,
        "layers": cfg.layers,
        "dropout": cfg.dropout,
    }
    device = device_for(cfg.device)
    model = NeuralRecommender(SequentialTransformer(**parameters), device)
    histories = [
        rows.sort_values(["timestamp", "item_id"]).item_id.astype(int).tolist()
        for _, rows in frame.groupby("user_id")
    ]
    dataset = (
        CausalExamples(histories, cfg.max_length)
        if objective == "causal"
        else MaskedExamples(
            histories,
            cfg.max_length,
            len(items) + 1,
            sorted(frame.item_id.unique().tolist()),
            cfg.mask_probability,
            seed,
        )
    )
    if not len(dataset):
        raise ValueError(f"No {objective} training examples")
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.AdamW(model.network.parameters(), lr=learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    best_score, stale, logs = -1.0, 0, []
    best_state = None
    for epoch in range(cfg.epochs):
        if isinstance(dataset, MaskedExamples):
            dataset.epoch = epoch
        model.network.train()
        running_loss, batches = 0.0, 0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            tokens = batch[0].to(device)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                if objective == "causal":
                    positions, labels = batch[1].to(device), batch[2].to(device)
                    logits = model.network(
                        tokens, (torch.arange(len(tokens), device=device), positions)
                    )
                    loss = nn.functional.cross_entropy(logits, labels)
                else:
                    labels = batch[1].to(device)
                    supervised = labels.ne(0)
                    logits = model.network(tokens, supervised)
                    loss = nn.functional.cross_entropy(logits, labels[supervised])
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.network.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.detach())
            batches += 1
        reports = evaluate(model, cases, items, mode, cfg.k)
        score = validation_score(reports, cfg.k)
        logs.append(
            {"epoch": epoch + 1, "training_loss": running_loss / batches, "validation_ndcg": score}
        )
        if score > best_score:
            best_score, stale = score, 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.network.state_dict().items()
            }
        else:
            stale += 1
        if stale >= cfg.patience:
            break
    model.network.load_state_dict(best_state)
    return model, parameters, logs


def environment() -> dict:
    names = ["numpy", "pandas", "scipy", "scikit-learn", "torch", "fastapi"]
    return {
        "python": platform.python_version(),
        "platform": platform.system() + " " + platform.machine(),
        "logical_cpus": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_total_memory_mib": torch.cuda.get_device_properties(0).total_memory / 2**20
        if torch.cuda.is_available()
        else None,
        "versions": {name: importlib.metadata.version(name) for name in names},
    }


def load_test_exclusions(config: Config) -> tuple[set[str], dict | None]:
    path = config.data.test_exclude_users_file
    if path is None:
        return set(), None
    data = json.loads(path.read_text())
    users = data.get("user_ids")
    if not isinstance(users, list) or not all(
        isinstance(user, str) and user.startswith("user_") for user in users
    ):
        raise ValueError("Test exclusions must contain a user_ids string list")
    return set(users), {
        "sha256": digest_file(path),
        "users": len(set(users)),
        "source_freeze_sha256": data.get("source_freeze_sha256"),
    }


def source_hashes() -> dict:
    root = Path(__file__).parent
    paths = [
        root / name
        for name in [
            "config.py",
            "data.py",
            "metrics.py",
            "evaluation.py",
            "artifacts.py",
            "experiment.py",
        ]
    ] + sorted((root / "models").glob("*.py"))
    return {str(path.relative_to(root)): digest_file(path) for path in paths}


def run_validation(config: Config) -> dict:
    cfg = config.training
    output = cfg.output_dir
    if (output / "freeze.json").exists():
        raise FileExistsError("A frozen run already exists; choose a fresh training.output_dir")
    seed_everything(config.seed)
    frame, items = load_prepared(config.data.output_dir)
    _, exclusions = load_test_exclusions(config)
    train = frame[frame.split.eq("train")].copy()
    cases = queries(frame, "validation", cfg.max_eval_users, config.seed)
    if not cases:
        raise ValueError(
            "No comparable validation queries; inspect training-only filtering and data statistics"
        )
    output.mkdir(parents=True, exist_ok=True)
    estimate = (
        cfg.batch_size * cfg.max_length * (len(items) + 1) * 4
        + (len(items) + 2) * cfg.dimension * 16
    ) / 2**20
    resources = {
        "training_interactions": len(train),
        "users": int(train.user_id.nunique()),
        "catalog_items": len(items),
        "estimated_major_tensor_mib": estimate,
        "estimate_scope": "Upper bound for one dense logits tensor plus item parameters/gradients/optimizer states; excludes interpreter, attention activations and allocator overhead",
        "device": device_for(cfg.device),
    }
    (output / "resources.json").write_text(json.dumps(resources, indent=2) + "\n")
    selections, results = [], []
    scopes = [("cross", None)] if "cross" in cfg.history_modes else []
    if "single" in cfg.history_modes:
        scopes += [("single", domain) for domain in config.data.domains]
    for mode, domain in scopes:
        scope_frame = train if domain is None else train[train.domain.eq(domain)]
        scope_cases = (
            cases if domain is None else [case for case in cases if case["domain"] == domain]
        )
        if scope_frame.empty or not scope_cases:
            continue
        for name in cfg.models:
            rates = cfg.neural_learning_rates if name in {"causal", "masked"} else [None]
            best, best_score = None, -1.0
            for candidate, learning_rate in enumerate(rates):
                model = None
                training_device = device_for(cfg.device) if name in {"causal", "masked"} else "cpu"
                if training_device == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                seed_everything(config.seed)
                parameters, logs = {}, []
                if name == "popular":
                    model = Popular().fit(scope_frame, len(items))
                elif name == "itemknn":
                    model = ItemKNN(cfg.knn_neighbors).fit(scope_frame, len(items))
                elif name == "als":
                    parameters = {
                        "dimension": cfg.dimension,
                        "iterations": cfg.als_iterations,
                        "regularization": cfg.als_regularization,
                        "alpha": cfg.als_alpha,
                        "seed": config.seed,
                    }
                    model = ALS(**parameters).fit(scope_frame, len(items))
                else:
                    model, parameters, logs = fit_neural(
                        scope_frame, items, scope_cases, cfg, name, mode, learning_rate, config.seed
                    )
                if training_device == "cuda":
                    torch.cuda.synchronize()
                duration = time.perf_counter() - start
                peak_memory = (
                    torch.cuda.max_memory_allocated() / 2**20 if training_device == "cuda" else None
                )
                reports = evaluate(model, scope_cases, items, mode, cfg.k)
                model_id = f"{mode}:{domain + ':' if domain else ''}{name}"
                relative = Path(mode) / (domain or "all") / name / str(candidate)
                metadata = {
                    "model": name,
                    "history_mode": mode,
                    "domain": domain,
                    "parameters": parameters,
                    "learning_rate": learning_rate,
                    "seed": config.seed,
                }
                save_model(model, output / relative, metadata)
                record = {
                    "id": model_id,
                    "path": str(relative),
                    **metadata,
                    "training_seconds": duration,
                    "training_device": training_device,
                    "peak_cuda_allocated_mib": peak_memory,
                    "training_log": logs,
                    "validation": reports,
                }
                results.append(record)
                score = validation_score(reports, cfg.k)
                if score > best_score:
                    best, best_score = record, score
                print(f"Validated {model_id} candidate={candidate} ndcg={score:.6f}", flush=True)
            selections.append(copy.deepcopy(best))
    if not selections:
        raise ValueError("No models could be fitted for the selected scopes")
    (output / "validation.json").write_text(json.dumps(results, indent=2) + "\n")
    hashes = {
        str(path.relative_to(output)): digest_file(path)
        for selection in selections
        for path in (output / selection["path"]).iterdir()
        if path.is_file()
    }
    frozen = {
        "created_at": datetime.now(UTC).isoformat(),
        "config": config.model_dump(mode="json"),
        "environment": environment(),
        "data_sha256": digest_file(config.data.output_dir / "interactions.csv"),
        "items_sha256": digest_file(config.data.output_dir / "items.json"),
        "source_sha256": source_hashes(),
        "artifact_sha256": hashes,
        "selections": selections,
        "validation_query_count": len(cases),
        "test_exclusions": exclusions,
        "protocol": "Global timestamp boundaries; first target per user; same cases and target-domain candidate catalog for both history modes; train-only vocabulary; validation-only hyperparameter/checkpoint selection",
    }
    (output / "freeze.json").write_text(json.dumps(frozen, indent=2) + "\n")
    return {
        "run": str(output),
        "selected_models": len(selections),
        "validation_queries": len(cases),
        "test_evaluated": False,
    }


def run_test(run: str | Path) -> dict:
    output = Path(run)
    if (output / "test.json").exists():
        raise FileExistsError(
            "Final test already recorded; use the existing result rather than retuning on test"
        )
    frozen = json.loads((output / "freeze.json").read_text())
    config = Config.model_validate(frozen["config"])
    excluded_users, exclusions = load_test_exclusions(config)
    if exclusions != frozen.get("test_exclusions"):
        raise ValueError("Test exclusions changed after configuration freeze")
    for filename, field in [("interactions.csv", "data_sha256"), ("items.json", "items_sha256")]:
        if digest_file(config.data.output_dir / filename) != frozen[field]:
            raise ValueError("Prepared data changed after configuration freeze")
    if source_hashes() != frozen["source_sha256"]:
        raise ValueError("ML source changed after configuration freeze; validate a new run")
    for relative, expected in frozen["artifact_sha256"].items():
        if digest_file(output / relative) != expected:
            raise ValueError("Model artifact changed after configuration freeze")
    seed_everything(config.seed)
    frame, items = load_prepared(config.data.output_dir)
    cases = queries(
        frame, "test", config.training.max_eval_users, config.seed, exclude_users=excluded_users
    )
    if not cases:
        raise ValueError("No comparable final test queries")
    results = []
    for selection in frozen["selections"]:
        scope_cases = (
            cases
            if selection["domain"] is None
            else [case for case in cases if case["domain"] == selection["domain"]]
        )
        reports = evaluate(
            load_model(output / selection["path"], device=device_for(config.training.device)),
            scope_cases,
            items,
            selection["history_mode"],
            config.training.k,
        )
        results.extend(
            {"id": selection["id"], "model": selection["model"], **row} for row in reports
        )
    result = {
        "created_at": datetime.now(UTC).isoformat(),
        "freeze_sha256": digest_file(output / "freeze.json"),
        "test_queries": len(cases),
        "results": results,
        "environment": environment(),
    }
    (output / "test.json").write_text(json.dumps(result, indent=2) + "\n")
    return result

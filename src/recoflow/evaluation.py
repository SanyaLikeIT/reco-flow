"""Chronological queries shared by single- and cross-domain experiments."""

import time

import numpy as np
import pandas as pd

from recoflow.data import stable_key
from recoflow.metrics import rank, ranking_metrics


def queries(
    frame: pd.DataFrame,
    phase: str,
    max_users: int,
    seed: int,
    exclude_users: set[str] | None = None,
) -> list[dict]:
    if phase not in {"validation", "test"}:
        raise ValueError("Evaluation phase must be validation or test")
    result = []
    groups = {
        user: rows.sort_values(["timestamp", "item_id"]) for user, rows in frame.groupby("user_id")
    }
    for user in sorted(groups, key=lambda value: stable_key(value, seed)):
        if exclude_users and user in exclude_users:
            continue
        rows = groups[user]
        heldout = rows[rows.split.eq(phase)]
        if heldout.empty:
            continue
        target = heldout.iloc[0]
        context = rows[rows.timestamp.lt(target.timestamp)]
        # Identical query eligibility for both history conditions.
        if not context.domain.eq(target.domain).any():
            continue
        result.append(
            {
                "user_id": user,
                "target": int(target.item_id),
                "domain": str(target.domain),
                "timestamp": int(target.timestamp),
                "history": context.item_id.astype(int).tolist(),
                "single_history": context.loc[context.domain.eq(target.domain), "item_id"]
                .astype(int)
                .tolist(),
            }
        )
        if len(result) >= max_users:
            break
    return result


def evaluate(model, cases: list[dict], items: list[dict], history_mode: str, k: int) -> list[dict]:
    reports = []
    for domain in sorted({case["domain"] for case in cases}):
        candidates = [i["item_id"] for i in items if i["domain"] == domain]
        relevant = [case for case in cases if case["domain"] == domain]
        if not relevant:
            continue
        warmup = relevant[0]["history" if history_mode == "cross" else "single_history"]
        model.scores(warmup)
        predictions, targets, latencies = [], [], []
        for case in relevant:
            history = case["history" if history_mode == "cross" else "single_history"]
            start = time.perf_counter()
            predictions.append(rank(model.scores(history), history, candidates, len(candidates)))
            latencies.append((time.perf_counter() - start) * 1000)
            targets.append(case["target"])
        metrics = ranking_metrics(predictions, targets, len(candidates), k)
        reports.append(
            {
                "domain": domain,
                "history_mode": history_mode,
                "inference_device": getattr(model, "device", "cpu"),
                **metrics,
                "latency_ms_p50": float(np.median(latencies)),
                "latency_ms_p95": float(np.percentile(latencies, 95)),
                "protocol": "full target-domain catalog; seen items excluded; one earliest target per user; complete-ranking MRR",
            }
        )
    return reports

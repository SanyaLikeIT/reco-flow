"""Full-catalog single-target ranking with deterministic ties."""

import numpy as np


def rank(scores: np.ndarray, history: list[int], candidates: list[int], k: int) -> list[int]:
    ids = np.asarray(sorted(set(candidates) - set(history)), dtype=np.int64)
    ids = ids[(ids > 0) & (ids < len(scores))]
    ids = ids[np.isfinite(scores[ids])]
    order = np.lexsort((ids, -scores[ids]))
    return ids[order[:k]].tolist()


def ranking_metrics(
    recommendations: list[list[int]], targets: list[int], catalog_size: int, k: int
) -> dict:
    if len(recommendations) != len(targets) or not targets or catalog_size < 1:
        raise ValueError("Nonempty aligned predictions, targets and catalog are required")
    hits, ndcg, reciprocal = [], [], []
    for predicted, target in zip(recommendations, targets, strict=True):
        if len(set(predicted)) != len(predicted):
            raise ValueError("Duplicate recommendations")
        position = predicted.index(target) + 1 if target in predicted else None
        hits.append(float(position is not None and position <= k))
        ndcg.append(1 / np.log2(position + 1) if position and position <= k else 0.0)
        reciprocal.append(1 / position if position else 0.0)
    # MRR uses the complete candidate ranking, while coverage uses only top K.
    return {
        f"recall@{k}": float(np.mean(hits)),
        f"ndcg@{k}": float(np.mean(ndcg)),
        "mrr": float(np.mean(reciprocal)),
        f"hit_rate@{k}": float(np.mean(hits)),
        "coverage": len({i for rows in recommendations for i in rows[:k]}) / catalog_size,
        "queries": len(targets),
    }

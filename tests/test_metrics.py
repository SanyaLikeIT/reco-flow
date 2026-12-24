import numpy as np
import pytest

from recoflow.metrics import rank, ranking_metrics


def test_hand_calculated_metrics_and_full_mrr():
    result = ranking_metrics([[3, 2, 1], [1, 2, 3]], [2, 3], 4, 2)
    assert result["recall@2"] == result["hit_rate@2"] == 0.5
    assert result["ndcg@2"] == pytest.approx((1 / np.log2(3)) / 2)
    assert result["mrr"] == pytest.approx((1 / 2 + 1 / 3) / 2)
    assert result["coverage"] == 3 / 4


def test_seen_items_invalid_scores_and_deterministic_ties():
    assert rank(np.array([100, 4, 4, np.nan, np.inf, 1]), [1], [0, 1, 2, 3, 4, 5], 10) == [2, 5]
    with pytest.raises(ValueError):
        ranking_metrics([[1, 1]], [1], 2, 1)
    with pytest.raises(ValueError):
        ranking_metrics([], [], 2, 1)

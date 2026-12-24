import numpy as np
import pytest

from recoflow.models.classical import ALS, ItemKNN, Popular


@pytest.mark.parametrize("model", [Popular(), ItemKNN(neighbors=2), ALS(dimension=4, iterations=2)])
def test_baselines_score_full_catalog_and_unknown_users(model, tiny_frame):
    fitted = model.fit(tiny_frame, 8)
    for history in [[1, 2], []]:
        scores = fitted.scores(history)
        assert scores.shape == (9,)
        assert np.isfinite(scores).all()
    if isinstance(model, ItemKNN):
        assert model.similarity.diagonal().sum() == 0
        assert np.diff(model.similarity.indptr).max() <= 2


def test_als_seed_reproducibility(tiny_frame):
    left = ALS(dimension=4, iterations=2, seed=7).fit(tiny_frame, 8)
    right = ALS(dimension=4, iterations=2, seed=7).fit(tiny_frame, 8)
    np.testing.assert_array_equal(left.items, right.items)

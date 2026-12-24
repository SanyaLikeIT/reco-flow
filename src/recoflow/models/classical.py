"""Readable implicit-feedback baselines with history-based user inference."""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize


def interaction_matrix(frame: pd.DataFrame, n_items: int) -> sparse.csr_matrix:
    users = {u: i for i, u in enumerate(sorted(frame.user_id.unique()))}
    rows = frame.user_id.map(users).to_numpy()
    matrix = sparse.csr_matrix(
        (np.ones(len(frame)), (rows, frame.item_id)), shape=(len(users), n_items + 1)
    )
    matrix.data[:] = 1.0
    return matrix


class Popular:
    def fit(self, frame: pd.DataFrame, n_items: int):
        self.popularity = np.bincount(frame.item_id, minlength=n_items + 1).astype(float)
        return self

    def scores(self, history: list[int]) -> np.ndarray:
        return self.popularity.copy()


class ItemKNN:
    def __init__(self, neighbors: int = 50):
        self.neighbors = neighbors

    def fit(self, frame: pd.DataFrame, n_items: int):
        matrix = normalize(interaction_matrix(frame, n_items).T.tocsr(), axis=1)
        # Row blocks bound intermediate memory; never form a dense item-item matrix.
        blocks = []
        for start in range(0, n_items + 1, 256):
            block = (matrix[start : start + 256] @ matrix.T).tocsr()
            for row in range(block.shape[0]):
                lo, hi = block.indptr[row : row + 2]
                values = block.data[lo:hi]
                indices = block.indices[lo:hi]
                values[indices == start + row] = 0
                if len(values) > self.neighbors:
                    keep = np.lexsort((indices, -values))[: self.neighbors]
                    remove = np.ones(len(values), dtype=bool)
                    remove[keep] = False
                    values[remove] = 0
            block.eliminate_zeros()
            blocks.append(block)
        self.similarity = sparse.vstack(blocks).tocsr()
        self.popularity = Popular().fit(frame, n_items).popularity
        return self

    def scores(self, history: list[int]) -> np.ndarray:
        return (
            np.asarray(self.similarity[history].sum(axis=0)).ravel()
            if history
            else self.popularity.copy()
        )


class ALS:
    """Hu-style implicit ALS; solve small normal equations instead of inverting matrices."""

    def __init__(self, dimension=32, iterations=8, regularization=0.1, alpha=20, seed=42):
        self.dimension, self.iterations = dimension, iterations
        self.regularization, self.alpha, self.seed = regularization, alpha, seed

    def solve(self, fixed: np.ndarray, indices: np.ndarray, gram: np.ndarray) -> np.ndarray:
        observed = fixed[indices]
        lhs = (
            gram + self.alpha * observed.T @ observed + self.regularization * np.eye(self.dimension)
        )
        rhs = (1 + self.alpha) * observed.sum(axis=0)
        return np.linalg.solve(lhs, rhs)

    def fit(self, frame: pd.DataFrame, n_items: int):
        matrix = interaction_matrix(frame, n_items)
        transposed = matrix.T.tocsr()
        rng = np.random.default_rng(self.seed)
        users = rng.normal(0, 0.01, (matrix.shape[0], self.dimension))
        self.items = rng.normal(0, 0.01, (n_items + 1, self.dimension))
        for _ in range(self.iterations):
            for observed, fixed, destination in [
                (matrix, self.items, users),
                (transposed, users, self.items),
            ]:
                gram = fixed.T @ fixed
                for row in range(observed.shape[0]):
                    ids = observed.indices[observed.indptr[row] : observed.indptr[row + 1]]
                    destination[row] = self.solve(fixed, ids, gram)
        self.items[0] = 0
        return self

    def scores(self, history: list[int]) -> np.ndarray:
        user = self.solve(self.items, np.array(history, dtype=int), self.items.T @ self.items)
        return self.items @ user

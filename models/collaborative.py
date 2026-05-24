import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.metrics.pairwise import cosine_similarity


class UserCF:
    """User-based Collaborative Filtering using cosine similarity on mean-centered ratings.

    For each target user, finds the K most similar users, then predicts ratings as a
    similarity-weighted average of those neighbours' mean-centered ratings.
    """

    def __init__(self, k_neighbors: int = 40):
        self.k = k_neighbors
        self._user_means: dict[int, float] = {}
        self._user_idx: dict[int, int] = {}
        self._idx_user: dict[int, int] = {}
        self._isbn_idx: dict[str, int] = {}
        self._idx_isbn: dict[int, str] = {}
        self._matrix: np.ndarray | None = None       # dense mean-centered (n_users, n_items)
        self._sim: np.ndarray | None = None           # (n_users, n_users)
        self._rated: dict[int, set] = {}              # user_id → set of ISBNs rated in train

    def fit(self, train_df: pd.DataFrame) -> "UserCF":
        users = sorted(train_df["user_id"].unique())
        items = sorted(train_df["isbn"].unique())

        self._user_idx = {u: i for i, u in enumerate(users)}
        self._idx_user = {i: u for i, u in enumerate(users)}
        self._isbn_idx = {b: i for i, b in enumerate(items)}
        self._idx_isbn = {i: b for i, b in enumerate(items)}

        # Build sparse rating matrix
        row = train_df["user_id"].map(self._user_idx).values
        col = train_df["isbn"].map(self._isbn_idx).values
        data = train_df["rating"].values.astype(np.float32)
        sparse = csr_matrix((data, (row, col)), shape=(len(users), len(items)))

        # Mean-center per user (subtract each user's mean over rated items only)
        dense = sparse.toarray()
        self._user_means = {}
        for uid, i in self._user_idx.items():
            rated_vals = dense[i, dense[i] > 0]
            self._user_means[uid] = rated_vals.mean() if len(rated_vals) > 0 else 0.0
            dense[i, dense[i] > 0] -= self._user_means[uid]

        self._matrix = dense
        self._sim = cosine_similarity(dense)  # (n_users, n_users)
        np.fill_diagonal(self._sim, 0)        # exclude self-similarity

        self._rated = (
            train_df.groupby("user_id")["isbn"].apply(set).to_dict()
        )
        return self

    def predict(self, user_id: int, isbn: str) -> float:
        if user_id not in self._user_idx or isbn not in self._isbn_idx:
            return self._global_mean()

        u_i = self._user_idx[user_id]
        b_i = self._isbn_idx[isbn]
        sim_row = self._sim[u_i]

        # Top-K neighbours that actually rated this book
        book_col = self._matrix[:, b_i]
        rated_mask = book_col != 0
        if rated_mask.sum() == 0:
            return self._user_means.get(user_id, self._global_mean())

        sims = sim_row * rated_mask
        top_k = np.argsort(sims)[::-1][:self.k]
        top_k = [i for i in top_k if rated_mask[i] and sims[i] > 0]

        if not top_k:
            return self._user_means.get(user_id, self._global_mean())

        weights = np.array([sims[i] for i in top_k])
        centered_ratings = np.array([
            self._matrix[i, b_i] + self._user_means[self._idx_user[i]]
            for i in top_k
        ])
        pred = np.dot(weights, centered_ratings) / (weights.sum() + 1e-9)
        return float(np.clip(pred, 1, 10))

    def recommend(self, user_id: int, n: int = 10) -> list[str]:
        if user_id not in self._user_idx:
            return []

        u_i = self._user_idx[user_id]
        sim_row = self._sim[u_i]
        top_k_users = np.argsort(sim_row)[::-1][:self.k]

        scores: dict[int, float] = {}
        weights_sum: dict[int, float] = {}
        rated = self._rated.get(user_id, set())

        for nb_i in top_k_users:
            w = sim_row[nb_i]
            if w <= 0:
                continue
            nb_id = self._idx_user[nb_i]
            nb_mean = self._user_means.get(nb_id, 0.0)
            for b_i, centered_r in enumerate(self._matrix[nb_i]):
                if centered_r == 0:
                    continue
                isbn = self._idx_isbn[b_i]
                if isbn in rated:
                    continue
                actual = centered_r + nb_mean
                scores[b_i] = scores.get(b_i, 0.0) + w * actual
                weights_sum[b_i] = weights_sum.get(b_i, 0.0) + w

        ranked = sorted(
            scores.keys(),
            key=lambda b: scores[b] / (weights_sum[b] + 1e-9),
            reverse=True,
        )
        return [self._idx_isbn[b] for b in ranked[:n]]

    def _global_mean(self) -> float:
        if not self._user_means:
            return 5.0
        return float(np.mean(list(self._user_means.values())))


class ItemCF:
    """Item-based Collaborative Filtering using cosine similarity between item vectors.

    For each unrated book, predicts score as similarity-weighted average of the user's
    ratings on similar books.
    """

    def __init__(self, k_neighbors: int = 40):
        self.k = k_neighbors
        self._user_idx: dict[int, int] = {}
        self._isbn_idx: dict[str, int] = {}
        self._idx_isbn: dict[int, str] = {}
        self._sim: np.ndarray | None = None    # (n_items, n_items)
        self._matrix: np.ndarray | None = None # (n_users, n_items) raw ratings
        self._rated: dict[int, set] = {}

    def fit(self, train_df: pd.DataFrame) -> "ItemCF":
        users = sorted(train_df["user_id"].unique())
        items = sorted(train_df["isbn"].unique())

        self._user_idx = {u: i for i, u in enumerate(users)}
        self._isbn_idx = {b: i for i, b in enumerate(items)}
        self._idx_isbn = {i: b for i, b in enumerate(items)}

        row = train_df["user_id"].map(self._user_idx).values
        col = train_df["isbn"].map(self._isbn_idx).values
        data = train_df["rating"].values.astype(np.float32)
        sparse = csr_matrix((data, (row, col)), shape=(len(users), len(items)))

        self._matrix = sparse.toarray()
        # Similarity computed on item vectors (columns of user-item matrix)
        self._sim = cosine_similarity(self._matrix.T)  # (n_items, n_items)
        np.fill_diagonal(self._sim, 0)

        self._rated = (
            train_df.groupby("user_id")["isbn"].apply(set).to_dict()
        )
        return self

    def predict(self, user_id: int, isbn: str) -> float:
        if user_id not in self._user_idx or isbn not in self._isbn_idx:
            return 5.0

        u_i = self._user_idx[user_id]
        b_i = self._isbn_idx[isbn]

        user_ratings = self._matrix[u_i]          # ratings this user gave to all items
        sim_row = self._sim[b_i]                  # similarity of target book to all books

        rated_mask = user_ratings > 0
        if rated_mask.sum() == 0:
            return 5.0

        sims = sim_row * rated_mask
        top_k = np.argsort(sims)[::-1][:self.k]
        top_k = [i for i in top_k if rated_mask[i] and sims[i] > 0]

        if not top_k:
            return 5.0

        weights = np.array([sims[i] for i in top_k])
        ratings = np.array([user_ratings[i] for i in top_k])
        pred = np.dot(weights, ratings) / (weights.sum() + 1e-9)
        return float(np.clip(pred, 1, 10))

    def recommend(self, user_id: int, n: int = 10) -> list[str]:
        if user_id not in self._user_idx:
            return []

        u_i = self._user_idx[user_id]
        user_ratings = self._matrix[u_i]
        rated = self._rated.get(user_id, set())
        rated_indices = [self._isbn_idx[b] for b in rated if b in self._isbn_idx]

        if not rated_indices:
            return []

        # Score each unrated book as weighted sum over rated books
        scores = {}
        for b_i in range(self._matrix.shape[1]):
            isbn = self._idx_isbn[b_i]
            if isbn in rated:
                continue
            sims = self._sim[b_i, rated_indices]
            ratings = user_ratings[rated_indices]
            w_sum = sims.sum() + 1e-9
            if w_sum <= 1e-9:
                continue
            scores[b_i] = float(np.dot(sims, ratings) / w_sum)

        ranked = sorted(scores.keys(), key=lambda b: scores[b], reverse=True)
        return [self._idx_isbn[b] for b in ranked[:n]]


class SVDRecommender:
    """Matrix Factorization via Truncated SVD (scipy.sparse.linalg.svds).

    Decomposes the mean-centered user-item matrix into latent factors, then
    reconstructs the full rating matrix for prediction and ranking.
    """

    def __init__(self, n_factors: int = 50):
        self.n_factors = n_factors
        self._user_idx: dict[int, int] = {}
        self._idx_user: dict[int, int] = {}
        self._isbn_idx: dict[str, int] = {}
        self._idx_isbn: dict[int, str] = {}
        self._user_means: dict[int, float] = {}
        self._predicted: np.ndarray | None = None  # reconstructed (n_users, n_items)
        self._rated: dict[int, set] = {}
        self._global_mean: float = 5.0

    def fit(self, train_df: pd.DataFrame) -> "SVDRecommender":
        users = sorted(train_df["user_id"].unique())
        items = sorted(train_df["isbn"].unique())

        self._user_idx = {u: i for i, u in enumerate(users)}
        self._idx_user = {i: u for i, u in enumerate(users)}
        self._isbn_idx = {b: i for i, b in enumerate(items)}
        self._idx_isbn = {i: b for i, b in enumerate(items)}

        row = train_df["user_id"].map(self._user_idx).values
        col = train_df["isbn"].map(self._isbn_idx).values
        data = train_df["rating"].values.astype(np.float64)
        sparse = csr_matrix((data, (row, col)), shape=(len(users), len(items)))

        dense = sparse.toarray()
        self._global_mean = train_df["rating"].mean()

        # Mean-center per user
        means = np.zeros(len(users))
        for uid, i in self._user_idx.items():
            rated_vals = dense[i, dense[i] > 0]
            means[i] = rated_vals.mean() if len(rated_vals) > 0 else self._global_mean
            self._user_means[uid] = float(means[i])
            dense[i, dense[i] > 0] -= means[i]

        # Truncated SVD — n_factors must be < min(shape)
        k = min(self.n_factors, min(dense.shape) - 1)
        U, sigma, Vt = svds(csr_matrix(dense), k=k)

        # Reconstruct and add user means back
        reconstructed = U @ np.diag(sigma) @ Vt
        reconstructed += means[:, np.newaxis]
        self._predicted = np.clip(reconstructed, 1, 10)

        self._rated = (
            train_df.groupby("user_id")["isbn"].apply(set).to_dict()
        )
        return self

    def predict(self, user_id: int, isbn: str) -> float:
        if user_id not in self._user_idx or isbn not in self._isbn_idx:
            return self._global_mean
        u_i = self._user_idx[user_id]
        b_i = self._isbn_idx[isbn]
        return float(self._predicted[u_i, b_i])

    def recommend(self, user_id: int, n: int = 10) -> list[str]:
        if user_id not in self._user_idx:
            return []
        u_i = self._user_idx[user_id]
        scores = self._predicted[u_i].copy()
        rated = self._rated.get(user_id, set())
        for isbn in rated:
            if isbn in self._isbn_idx:
                scores[self._isbn_idx[isbn]] = -np.inf
        top_indices = np.argsort(scores)[::-1][:n]
        return [self._idx_isbn[i] for i in top_indices]

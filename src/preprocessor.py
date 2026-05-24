import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split as _sk_split


def filter_sparse(
    ratings: pd.DataFrame,
    min_user_ratings: int = 5,
    min_book_ratings: int = 5,
) -> pd.DataFrame:
    """Iteratively remove users and books below minimum rating thresholds.

    Iterative because removing sparse users can make some books sparse, and vice versa.
    Converges in 2-3 passes for Book-Crossing.
    """
    df = ratings.copy()
    while True:
        prev_len = len(df)
        user_counts = df["user_id"].value_counts()
        df = df[df["user_id"].isin(user_counts[user_counts >= min_user_ratings].index)]
        book_counts = df["isbn"].value_counts()
        df = df[df["isbn"].isin(book_counts[book_counts >= min_book_ratings].index)]
        if len(df) == prev_len:
            break
    return df.reset_index(drop=True)


def train_test_split_ratings(
    ratings: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ratings into train/test sets, stratified by user so every user appears in both."""
    train_parts, test_parts = [], []
    for _, group in ratings.groupby("user_id"):
        if len(group) < 2:
            train_parts.append(group)
            continue
        tr, te = _sk_split(group, test_size=test_size, random_state=random_state)
        train_parts.append(tr)
        test_parts.append(te)

    train = pd.concat(train_parts).reset_index(drop=True)
    test = pd.concat(test_parts).reset_index(drop=True)
    return train, test


def build_user_item_matrix(ratings: pd.DataFrame) -> tuple[csr_matrix, list, list]:
    """Build a sparse user-item matrix from explicit ratings.

    Returns:
        matrix  — CSR sparse matrix (n_users × n_items)
        users   — ordered list of user_ids (row index)
        items   — ordered list of ISBNs (column index)
    """
    users = sorted(ratings["user_id"].unique())
    items = sorted(ratings["isbn"].unique())

    user_idx = {u: i for i, u in enumerate(users)}
    item_idx = {b: i for i, b in enumerate(items)}

    row = ratings["user_id"].map(user_idx).values
    col = ratings["isbn"].map(item_idx).values
    data = ratings["rating"].values.astype(np.float32)

    matrix = csr_matrix((data, (row, col)), shape=(len(users), len(items)))
    return matrix, users, items


def compute_sparsity(matrix: csr_matrix) -> float:
    """Return the fraction of entries that are zero."""
    total = matrix.shape[0] * matrix.shape[1]
    if total == 0:
        return 1.0
    return 1.0 - matrix.nnz / total

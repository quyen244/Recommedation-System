import numpy as np
import pandas as pd


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def precision_at_k(recommended: list, relevant: set, k: int = 10) -> float:
    top_k = recommended[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / k if k > 0 else 0.0


def recall_at_k(recommended: list, relevant: set, k: int = 10) -> float:
    if not relevant:
        return 0.0
    top_k = recommended[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended: list, relevant: set, k: int = 10) -> float:
    top_k = recommended[:k]
    dcg = sum(
        1.0 / np.log2(rank + 2)
        for rank, item in enumerate(top_k)
        if item in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(rank + 2) for rank in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_ranking(
    recommendations: dict[int, list],
    ground_truth: dict[int, set],
    k: int = 10,
) -> dict[str, float]:
    """Evaluate ranking metrics across all users.

    Args:
        recommendations: {user_id: [ranked list of ISBNs]}
        ground_truth:    {user_id: {set of relevant ISBNs}}
        k:               cutoff rank
    """
    precisions, recalls, ndcgs = [], [], []

    for user_id, recs in recommendations.items():
        relevant = ground_truth.get(user_id, set())
        if not relevant:
            continue
        precisions.append(precision_at_k(recs, relevant, k))
        recalls.append(recall_at_k(recs, relevant, k))
        ndcgs.append(ndcg_at_k(recs, relevant, k))

    return {
        f"precision@{k}": float(np.mean(precisions)),
        f"recall@{k}": float(np.mean(recalls)),
        f"ndcg@{k}": float(np.mean(ndcgs)),
        "n_users_evaluated": len(precisions),
    }


def evaluate_rating_prediction(
    predictions: pd.DataFrame,
) -> dict[str, float]:
    """Evaluate rating-prediction metrics.

    Args:
        predictions: DataFrame with columns ['rating', 'predicted']
    """
    y_true = predictions["rating"].values
    y_pred = predictions["predicted"].values
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
    }

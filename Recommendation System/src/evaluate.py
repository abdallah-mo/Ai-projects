import numpy as np


def hit_rate_at_k(y_true, y_pred, k=10):
    predictions = np.argsort(y_pred)[::-1][:k]
    return 1.0 if np.any(y_true[predictions] == 1) else 0.0


def ndcg_at_k(y_true, y_pred, k=10):
    predictions = np.argsort(y_pred)[::-1][:k]
    dcg = 0.0
    for i, idx in enumerate(predictions):
        if y_true[idx] == 1:
            dcg += 1.0 / np.log2(i + 2)
    idcg = 0.0
    count = min(k, int(np.sum(y_true)))
    for i in range(count):
        idcg += 1.0 / np.log2(i + 2)
    return dcg / idcg if idcg > 0 else 0.0


def precision_recall_at_k(y_true, y_pred, k=10):
    predictions = np.argsort(y_pred)[::-1][:k]
    true_positives = np.sum(y_true[predictions] == 1)
    precision = true_positives / k
    recall = true_positives / max(np.sum(y_true == 1), 1)
    return precision, recall


def evaluate_recommendations(model, user_indices, item_indices, ratings, k=10, batch_size=512):
    hit_rates = []
    ndcgs = []
    precisions = []
    recalls = []

    unique_users = np.unique(user_indices)
    all_items = np.arange(model.input[1].shape[1] if hasattr(model.input[1], "shape") else item_indices.max() + 1)

    for user_idx in unique_users:
        user_mask = user_indices == user_idx
        user_ratings = ratings[user_mask]
        user_items = item_indices[user_mask]

        user_input = np.full((len(all_items), 1), user_idx, dtype=np.int32)
        item_input = np.arange(len(all_items), dtype=np.int32).reshape(-1, 1)

        preds = model.predict([user_input, item_input], batch_size=batch_size, verbose=0).flatten()

        true_ratings = np.zeros(len(all_items), dtype=np.int32)
        for item, rating in zip(user_items, user_ratings):
            if rating == 1:
                true_ratings[item] = 1

        hit_rates.append(hit_rate_at_k(true_ratings, preds, k))
        ndcgs.append(ndcg_at_k(true_ratings, preds, k))
        p, r = precision_recall_at_k(true_ratings, preds, k)
        precisions.append(p)
        recalls.append(r)

    return {
        "hit_rate": np.mean(hit_rates),
        "ndcg": np.mean(ndcgs),
        "precision": np.mean(precisions),
        "recall": np.mean(recalls),
    }


def print_metrics(metrics):
    print("=" * 40)
    print("Evaluation Results")
    print("=" * 40)
    for name, value in metrics.items():
        print(f"{name.capitalize():15s}: {value:.4f}")
    print("=" * 40)

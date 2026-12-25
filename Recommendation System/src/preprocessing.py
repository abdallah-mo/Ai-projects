import os

import numpy as np
import pandas as pd


def load_ratings(ratings_path):
    names = ["user_id", "movie_id", "rating", "timestamp"]
    df = pd.read_csv(ratings_path, sep="::", names=names, engine="python")
    return df


def load_movies(movies_path):
    names = ["movie_id", "title", "genres"]
    df = pd.read_csv(
        movies_path, sep="::", names=names, engine="python", encoding="ISO-8859-1"
    )
    df["genre_list"] = df["genres"].str.split("|")
    return df


def load_users(users_path):
    names = ["user_id", "gender", "age", "occupation", "zip_code"]
    df = pd.read_csv(users_path, sep="::", names=names, engine="python")
    return df


def binarize_ratings(df, threshold=4):
    df = df.copy()
    df["rating"] = (df["rating"] >= threshold).astype(np.int32)
    return df


def create_mappings(df, user_col="user_id", item_col="movie_id"):
    unique_users = sorted(df[user_col].unique())
    unique_items = sorted(df[item_col].unique())

    user_to_idx = {uid: i for i, uid in enumerate(unique_users)}
    item_to_idx = {mid: i for i, mid in enumerate(unique_items)}
    idx_to_user = {i: uid for uid, i in user_to_idx.items()}
    idx_to_item = {i: mid for mid, i in item_to_idx.items()}

    return user_to_idx, item_to_idx, idx_to_user, idx_to_item


def encode_interactions(df, user_to_idx, item_to_idx):
    df = df.copy()
    df["user_idx"] = df["user_id"].map(user_to_idx)
    df["item_idx"] = df["movie_id"].map(item_to_idx)
    return df


def negative_sampling(positive_df, num_items, num_negatives=4, seed=42):
    rng = np.random.default_rng(seed)
    neg_rows = []

    for user_idx, group in positive_df.groupby("user_idx"):
        pos_items = set(group["item_idx"].values)
        neg_candidates = [i for i in range(num_items) if i not in pos_items]

        if len(neg_candidates) == 0:
            continue

        sampled = rng.choice(
            neg_candidates, size=min(num_negatives, len(neg_candidates)), replace=False
        )
        for item_idx in sampled:
            neg_rows.append({"user_idx": user_idx, "item_idx": item_idx, "rating": 0})

    neg_df = pd.DataFrame(neg_rows, columns=["user_idx", "item_idx", "rating"])
    return neg_df


def prepare_data(ratings_path, movies_path, users_path=None, num_negatives=4, seed=42):
    print("Loading ratings...")
    ratings = load_ratings(ratings_path)

    print("Loading movies...")
    movies = load_movies(movies_path)

    users = None
    if users_path and os.path.exists(users_path):
        print("Loading users...")
        users = load_users(users_path)

    print(f"Total ratings: {len(ratings)}")
    print(f"Total users: {ratings['user_id'].nunique()}")
    print(f"Total movies: {ratings['movie_id'].nunique()}")

    ratings = binarize_ratings(ratings, threshold=4)
    print(f"Positive ratings (>= 4): {ratings['rating'].sum()}")

    user_to_idx, item_to_idx, idx_to_user, idx_to_item = create_mappings(ratings)
    ratings = encode_interactions(ratings, user_to_idx, item_to_idx)

    num_users = len(user_to_idx)
    num_items = len(item_to_idx)
    print(f"Unique users: {num_users}, Unique items: {num_items}")

    positive = ratings[ratings["rating"] == 1].reset_index(drop=True)

    positive = positive.sort_values(
        ["user_idx", "timestamp", "item_idx"]
    ).drop_duplicates(["user_idx", "item_idx"], keep="last")
    positive = positive[positive.groupby("user_idx")["item_idx"].transform("size") >= 3]
    if positive.empty:
        raise ValueError("Need at least one user with three distinct positive items")
    position = positive.groupby("user_idx").cumcount(ascending=False)
    test_df = positive[position == 0]
    val_pos = positive[position == 1]
    train_pos = positive[position >= 2]
    negatives = negative_sampling(positive, num_items, num_negatives + 1, seed)
    is_val = negatives.groupby("user_idx").cumcount() == 0
    train_df = pd.concat([train_pos, negatives[~is_val]], ignore_index=True).sample(
        frac=1, random_state=seed
    )
    validation = pd.concat([val_pos, negatives[is_val]], ignore_index=True)
    seen = positive[position > 0].groupby("user_idx")["item_idx"].agg(set).to_dict()

    print(f"Train samples: {len(train_df)}, Test samples: {len(test_df)}")

    data = {
        "train": train_df,
        "validation": validation,
        "seen": seen,
        "test": test_df,
        "movies": movies,
        "users": users,
        "num_users": num_users,
        "num_items": num_items,
        "user_to_idx": user_to_idx,
        "item_to_idx": item_to_idx,
        "idx_to_user": idx_to_user,
        "idx_to_item": idx_to_item,
    }

    return data


if __name__ == "__main__":
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "ml-1m")
    ratings_path = os.path.join(data_dir, "ratings.dat")
    movies_path = os.path.join(data_dir, "movies.dat")

    if not os.path.exists(ratings_path):
        from data.download import download_movielens_1m

        data_dir = download_movielens_1m()
        ratings_path = os.path.join(data_dir, "ratings.dat")
        movies_path = os.path.join(data_dir, "movies.dat")

    data = prepare_data(ratings_path, movies_path)
    print("Data preparation complete!")
    print(f"Train size: {len(data['train'])}, Test size: {len(data['test'])}")

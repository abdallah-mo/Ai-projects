import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.preprocessing import (
    binarize_ratings,
    create_mappings,
    encode_interactions,
    load_movies,
    load_ratings,
    negative_sampling,
)


def test_load_ratings(tmp_path):
    ratings_file = tmp_path / "ratings.dat"
    ratings_file.write_text(
        "1::1::5::978300760\n1::2::3::978302109\n2::1::4::978301368\n"
    )

    df = load_ratings(str(ratings_file))
    assert len(df) == 3
    assert list(df.columns) == ["user_id", "movie_id", "rating", "timestamp"]
    assert df.iloc[0]["rating"] == 5


def test_load_movies(tmp_path):
    movies_file = tmp_path / "movies.dat"
    movies_file.write_text(
        "1::Toy Story (1995)::Animation|Children|Comedy\n2::Jumanji (1995)::Adventure|Children|Fantasy\n",
        encoding="ISO-8859-1",
    )

    df = load_movies(str(movies_file))
    assert len(df) == 2
    assert df.iloc[0]["title"] == "Toy Story (1995)"
    assert "Animation" in df.iloc[0]["genre_list"]


def test_binarize_ratings():
    df = pd.DataFrame(
        {
            "user_id": [1, 1, 2],
            "movie_id": [1, 2, 1],
            "rating": [5, 3, 4],
            "timestamp": [100, 200, 300],
        }
    )

    result = binarize_ratings(df, threshold=4)
    assert list(result["rating"]) == [1, 0, 1]


def test_create_mappings():
    df = pd.DataFrame(
        {
            "user_id": [1, 1, 2],
            "movie_id": [1, 2, 1],
            "rating": [5, 3, 4],
        }
    )

    user_to_idx, item_to_idx, idx_to_user, idx_to_item = create_mappings(df)

    assert len(user_to_idx) == 2
    assert len(item_to_idx) == 2
    assert user_to_idx[1] == 0
    assert user_to_idx[2] == 1
    assert item_to_idx[1] == 0
    assert item_to_idx[2] == 1
    assert idx_to_user[0] == 1
    assert idx_to_item[0] == 1


def test_encode_interactions():
    df = pd.DataFrame(
        {
            "user_id": [1, 2],
            "movie_id": [1, 2],
            "rating": [5, 4],
        }
    )
    user_to_idx = {1: 0, 2: 1}
    item_to_idx = {1: 0, 2: 1}

    result = encode_interactions(df, user_to_idx, item_to_idx)
    assert result["user_idx"].iloc[0] == 0
    assert result["item_idx"].iloc[1] == 1


def test_negative_sampling():
    positive_df = pd.DataFrame(
        {
            "user_idx": [0, 0, 1],
            "item_idx": [1, 3, 5],
            "rating": [1, 1, 1],
        }
    )

    neg_df = negative_sampling(positive_df, num_items=10, num_negatives=2, seed=42)

    assert len(neg_df) > 0
    assert all(neg_df["rating"] == 0)

    for idx in neg_df["item_idx"]:
        assert idx >= 0 and idx < 10

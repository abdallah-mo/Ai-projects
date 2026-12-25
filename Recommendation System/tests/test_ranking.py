import numpy as np
import pytest

from src.evaluate import evaluate_recommendations
from src.preprocessing import prepare_data


class Scores:
    def predict(self, inputs, **kwargs):
        return np.array([0.99, 0.1, 0.6, 0.8])[inputs[1]]


def test_catalog_and_discount():
    result = evaluate_recommendations(
        Scores(),
        np.array([1]),
        np.array([2]),
        np.array([1]),
        num_items=4,
        seen={1: {0}},
        k=2,
    )
    assert result == pytest.approx(
        {"hit_rate": 1, "recall": 1, "precision": 0.5, "ndcg": 1 / np.log2(3)}
    )


def test_overlap_rejected():
    with pytest.raises(ValueError, match="unseen"):
        evaluate_recommendations(
            Scores(),
            np.array([1]),
            np.array([2]),
            np.array([1]),
            num_items=4,
            seen={1: {2}},
        )


def test_temporal_holdout_and_negative_exclusion(tmp_path):
    movies = tmp_path / "movies.dat"
    movies.write_text("".join(f"{i}::Sample {i}::Drama\n" for i in range(10)))
    ratings = tmp_path / "ratings.dat"
    ratings.write_text("".join(f"1::{i}::{5 if i<4 else 1}::{i}\n" for i in range(10)))
    data = prepare_data(ratings, movies)
    train, val, test = [set(data[k].item_idx) for k in ("train", "validation", "test")]
    assert test == {3} and 2 in val and {0, 1} <= train
    assert data["seen"] == {0: {0, 1, 2}}
    assert not (train & val or train & test or val & test)

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    import tensorflow as tf

    import api.main as api
    from src.model import build_model

    tf.keras.utils.set_random_seed(42)
    (tmp_path / "movies.dat").write_text(
        "".join(f"{i}::Synthetic {i}::Action|Drama\n" for i in range(1, 8))
    )
    (tmp_path / "ratings.dat").write_text(
        "".join(f"1::{i}::{5 if i==1 else 2}::{i}\n" for i in range(1, 8))
    )
    monkeypatch.setattr(api, "download_movielens_1m", lambda: str(tmp_path))
    monkeypatch.setenv("MODELS_DIR", str(tmp_path))
    build_model(1, 7, embedding_size=4, mlp_layers=[4]).save(
        tmp_path / "ncf_final.keras"
    )
    with TestClient(app) as c:
        yield c


def test_limits_and_exclusion(client):
    assert client.get("/recommend/1?top_k=0").status_code == 422
    rows = client.get("/recommend/1?top_k=50").json()["recommendations"]
    assert {r["movie_id"] for r in rows} == set(range(2, 8))


def test_root_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "app" in data
    assert "Movie Recommendation System" in data["app"]
    assert "endpoints" in data


def test_genres_endpoint(client):
    response = client.get("/genres")
    assert response.status_code == 200
    data = response.json()
    assert "genres" in data
    assert len(data["genres"]) > 0
    assert "Action" in data["genres"]


def test_recommend_endpoint(client):
    response = client.get("/recommend/1?top_k=5")
    assert response.status_code == 200
    data = response.json()
    assert data["user_id"] == 1
    assert len(data["recommendations"]) == 5


def test_similar_endpoint(client):
    response = client.get("/similar/1?top_k=3")
    assert response.status_code == 200
    data = response.json()
    assert data["movie_id"] == 1
    assert len(data["similar_movies"]) == 3


def test_category_endpoint(client):
    response = client.get("/category/Action?top_k=3")
    assert response.status_code == 200
    data = response.json()
    assert data["genre"] == "Action"
    assert len(data["movies"]) > 0


def test_nonexistent_user(client):
    response = client.get("/recommend/99999")
    assert response.status_code == 404


def test_nonexistent_movie(client):
    response = client.get("/similar/99999")
    assert response.status_code == 404


def test_nonexistent_genre(client):
    response = client.get("/category/NonExistentGenreXYZ")
    assert response.status_code == 404

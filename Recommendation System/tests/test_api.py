import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from fastapi.testclient import TestClient
from api.main import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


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

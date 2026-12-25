import os
import sys
from contextlib import asynccontextmanager

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from typing import List

import tensorflow as tf
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from data.download import download_movielens_1m
from src.genre_recommender import GenreRecommender
from src.preprocessing import create_mappings, load_movies, load_ratings
from src.recommender import MovieRecommender

recommender = None
genre_recommender = None
movies_df = None
data_cache = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global recommender, genre_recommender, movies_df, data_cache

    data_dir = download_movielens_1m()
    ratings_path = os.path.join(data_dir, "ratings.dat")
    movies_path = os.path.join(data_dir, "movies.dat")

    models_dir = os.getenv("MODELS_DIR") or os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "models"
    )
    model_path = os.path.join(models_dir, "ncf_final.keras")

    movies_df = load_movies(movies_path)
    ratings = load_ratings(ratings_path)

    user_to_idx, item_to_idx, idx_to_user, idx_to_item = create_mappings(ratings)

    if os.path.exists(model_path):
        print(f"Loading model from {model_path}...")
        model = tf.keras.models.load_model(model_path, compile=False)
        print("Model loaded successfully!")

        recommender = MovieRecommender(
            model,
            movies_df,
            user_to_idx,
            item_to_idx,
            idx_to_user,
            idx_to_item,
            ratings_path,
        )
    else:
        print(f"WARNING: Model not found at {model_path}")
        print("Please run src/train.py first to train the model.")
        recommender = None

    genre_recommender = GenreRecommender(ratings_path, movies_path)
    print("Genre recommender ready!")

    data_cache = {
        "user_to_idx": user_to_idx,
        "item_to_idx": item_to_idx,
        "idx_to_user": idx_to_user,
        "idx_to_item": idx_to_item,
    }
    yield


app = FastAPI(
    title="Movie Recommendation System",
    description="Deep learning-based movie recommendations using Neural Collaborative Filtering",
    version="1.0.0",
    lifespan=lifespan,
)


class MovieRecommendation(BaseModel):
    movie_id: int
    title: str
    genres: str
    score: float


class SimilarMovie(BaseModel):
    movie_id: int
    title: str
    genres: str
    similarity: float


class GenreMovie(BaseModel):
    movie_id: int
    title: str
    genres: str
    rating_count: int
    avg_rating: float


class RecommendResponse(BaseModel):
    user_id: int
    top_k: int
    recommendations: List[MovieRecommendation]


class SimilarResponse(BaseModel):
    movie_id: int
    movie_title: str
    top_k: int
    similar_movies: List[SimilarMovie]


class CategoryResponse(BaseModel):
    genre: str
    top_k: int
    total_movies_in_genre: int
    movies: List[GenreMovie]


@app.get("/")
def read_root():
    return {
        "app": "Movie Recommendation System",
        "version": "1.0.0",
        "endpoints": {
            "/recommend/{user_id}": "Get top-N movie recommendations for a user",
            "/similar/{movie_id}": "Get similar movies based on embedding similarity",
            "/category/{genre}": "Get top movies in a genre by popularity",
            "/genres": "List all available genres",
        },
    }


@app.get("/recommend/{user_id}", response_model=RecommendResponse)
def get_recommendations(user_id: int, top_k: int = Query(10, ge=1, le=50)):
    if recommender is None:
        raise HTTPException(
            status_code=503, detail="Model not loaded. Train the model first."
        )

    recommendations = recommender.recommend_for_user(user_id, top_k=top_k)

    if not recommendations:
        raise HTTPException(status_code=404, detail=f"User {user_id} not found")

    return RecommendResponse(
        user_id=user_id,
        top_k=top_k,
        recommendations=[MovieRecommendation(**r) for r in recommendations],
    )


@app.get("/similar/{movie_id}", response_model=SimilarResponse)
def get_similar_movies(movie_id: int, top_k: int = Query(5, ge=1, le=20)):
    if recommender is None:
        raise HTTPException(
            status_code=503, detail="Model not loaded. Train the model first."
        )

    if movie_id not in data_cache["item_to_idx"]:
        raise HTTPException(status_code=404, detail=f"Movie {movie_id} not found")

    movie_title = movies_df[movies_df["movie_id"] == movie_id].iloc[0]["title"]
    similar = recommender.similar_movies(movie_id, top_k=top_k)

    return SimilarResponse(
        movie_id=movie_id,
        movie_title=movie_title,
        top_k=top_k,
        similar_movies=[SimilarMovie(**m) for m in similar],
    )


@app.get("/category/{genre}", response_model=CategoryResponse)
def get_category(
    genre: str, top_k: int = Query(10, ge=1, le=50), min_ratings: int = Query(0, ge=0)
):
    if genre_recommender is None:
        raise HTTPException(status_code=503, detail="Genre recommender not loaded.")

    result = genre_recommender.get_top_by_genre(
        genre, top_k=top_k, min_ratings=min_ratings
    )

    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])

    return CategoryResponse(
        genre=result["genre"],
        top_k=result["top_k"],
        total_movies_in_genre=result["total_movies_in_genre"],
        movies=[GenreMovie(**m) for m in result["movies"]],
    )


@app.get("/genres")
def list_genres():
    if genre_recommender is None:
        raise HTTPException(status_code=503, detail="Genre recommender not loaded.")
    return {"genres": genre_recommender.get_available_genres()}

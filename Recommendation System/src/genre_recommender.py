import pandas as pd


class GenreRecommender:
    def __init__(self, ratings_path, movies_path):
        self.movies_path = movies_path
        self.ratings_path = ratings_path
        self.genre_top_movies = None
        self._build_index()

    def _load_data(self):
        movie_names = ["movie_id", "title", "genres"]
        movies = pd.read_csv(
            self.movies_path,
            sep="::",
            names=movie_names,
            engine="python",
            encoding="ISO-8859-1",
        )

        rating_names = ["user_id", "movie_id", "rating", "timestamp"]
        ratings = pd.read_csv(
            self.ratings_path, sep="::", names=rating_names, engine="python"
        )

        return movies, ratings

    def _build_index(self):
        print("Building genre popularity index...")
        movies, ratings = self._load_data()

        movies["genre_list"] = movies["genres"].str.split("|")

        rating_counts = (
            ratings.groupby("movie_id")["rating"].agg(["count", "mean"]).reset_index()
        )
        rating_counts.columns = ["movie_id", "rating_count", "avg_rating"]

        movies_with_counts = movies.merge(
            rating_counts, on="movie_id", how="left"
        ).fillna(0)

        all_genres = set()
        for genres in movies["genre_list"]:
            all_genres.update(genres)

        self.genre_top_movies = {}

        for genre in sorted(all_genres):
            genre_mask = movies_with_counts["genre_list"].apply(lambda x: genre in x)
            genre_movies = movies_with_counts[genre_mask].copy()
            genre_movies = genre_movies.sort_values("rating_count", ascending=False)

            self.genre_top_movies[genre] = genre_movies
            print(f"  {genre}: {len(genre_movies)} movies")

        self.all_genres = sorted(all_genres)
        print(f"Total genres indexed: {len(self.all_genres)}")

    def get_top_by_genre(self, genre, top_k=10, min_ratings=0):
        if genre not in self.genre_top_movies:
            close_matches = [g for g in self.all_genres if genre.lower() in g.lower()]
            if close_matches:
                genre = close_matches[0]
            else:
                return {
                    "genre": genre,
                    "error": f"Genre '{genre}' not found. Available: {', '.join(self.all_genres)}",
                    "movies": [],
                }

        movies_df = self.genre_top_movies[genre]

        if min_ratings > 0:
            movies_df = movies_df[movies_df["rating_count"] >= min_ratings]

        top_movies = movies_df.head(top_k)

        results = []
        for _, row in top_movies.iterrows():
            results.append(
                {
                    "movie_id": int(row["movie_id"]),
                    "title": row["title"],
                    "genres": row["genres"],
                    "rating_count": int(row["rating_count"]),
                    "avg_rating": round(float(row["avg_rating"]), 2),
                }
            )

        return {
            "genre": genre,
            "top_k": top_k,
            "total_movies_in_genre": len(movies_df),
            "movies": results,
        }

    def get_available_genres(self):
        return self.all_genres

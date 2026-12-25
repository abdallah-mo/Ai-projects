import numpy as np

from src.preprocessing import load_ratings


class MovieRecommender:
    def __init__(
        self,
        model,
        movies_df,
        user_to_idx,
        item_to_idx,
        idx_to_user,
        idx_to_item,
        ratings_path=None,
    ):
        self.model = model
        self.movies = movies_df
        self.user_to_idx = user_to_idx
        self.item_to_idx = item_to_idx
        self.idx_to_user = idx_to_user
        self.idx_to_item = idx_to_item
        self.idx_to_movieid = idx_to_item
        self.movieid_to_idx = item_to_idx

        self.user_positive_items = {}
        if ratings_path is not None:
            ratings = load_ratings(ratings_path)
            pos_ratings = ratings[ratings["rating"] >= 4]
            for uid, group in pos_ratings.groupby("user_id"):
                if uid in self.user_to_idx:
                    idxs = [
                        self.item_to_idx[mid]
                        for mid in group["movie_id"].values
                        if mid in self.item_to_idx
                    ]
                    self.user_positive_items[self.user_to_idx[uid]] = set(idxs)

    def recommend_for_user(self, user_id, top_k=10, exclude_seen=True):
        if user_id not in self.user_to_idx:
            return []

        user_idx = self.user_to_idx[user_id]
        num_items = len(self.item_to_idx)

        user_input = np.full((num_items, 1), user_idx, dtype=np.int32)
        item_input = np.arange(num_items, dtype=np.int32).reshape(-1, 1)

        predictions = self.model.predict(
            [user_input, item_input], batch_size=512, verbose=0
        ).flatten()

        if exclude_seen and user_idx in self.user_positive_items:
            seen = self.user_positive_items[user_idx]
            for idx in seen:
                predictions[idx] = -np.inf

        ranked = np.argsort(predictions)[::-1]
        top_indices = ranked[np.isfinite(predictions[ranked])][:top_k]

        recommendations = []
        for idx in top_indices:
            movie_id = self.idx_to_item[idx]
            movie_info = self.movies[self.movies["movie_id"] == movie_id]
            if len(movie_info) > 0:
                title = movie_info.iloc[0]["title"]
                genres = movie_info.iloc[0]["genres"]
                score = float(predictions[idx])
                recommendations.append(
                    {
                        "movie_id": int(movie_id),
                        "title": title,
                        "genres": genres,
                        "score": round(score, 4),
                    }
                )

        return recommendations

    def similar_movies(self, movie_id, top_k=5):
        if movie_id not in self.item_to_idx:
            return []

        movie_idx = self.item_to_idx[movie_id]
        movie_embedding_layer = self.model.get_layer("item_embedding_gmf")
        item_embeddings = movie_embedding_layer.get_weights()[0]

        target_embedding = item_embeddings[movie_idx]
        similarities = np.dot(item_embeddings, target_embedding)
        norms = np.linalg.norm(item_embeddings, axis=1) * np.linalg.norm(
            target_embedding
        )
        similarities = similarities / (norms + 1e-8)

        ranked = np.argsort(similarities)[::-1]
        similar_indices = ranked[ranked != movie_idx][:top_k]

        similar = []
        for idx in similar_indices:
            mid = self.idx_to_item[idx]
            movie_info = self.movies[self.movies["movie_id"] == mid]
            if len(movie_info) > 0:
                title = movie_info.iloc[0]["title"]
                genres = movie_info.iloc[0]["genres"]
                similar.append(
                    {
                        "movie_id": int(mid),
                        "title": title,
                        "genres": genres,
                        "similarity": round(float(similarities[idx]), 4),
                    }
                )

        return similar

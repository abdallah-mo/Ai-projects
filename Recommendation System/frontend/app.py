import os

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="Movie Recommender", layout="wide")

st.title("Movie Recommendation System")
st.markdown("Neural Collaborative Filtering on MovieLens 1M")


def fetch_genres():
    try:
        r = requests.get(f"{API_BASE_URL}/genres", timeout=5)
        if r.status_code == 200:
            return r.json().get("genres", [])
    except:
        pass
    return []


tab1, tab2, tab3 = st.tabs(["Recommendations", "Similar Movies", "Browse by Genre"])

with tab1:
    st.header("Personalized Recommendations")
    uid = st.number_input("User ID", 1, 500, 1, key="uid")
    k = st.slider("Top K", 5, 50, 10, key="k1")

    if st.button("Get Recommendations", type="primary"):
        with st.spinner("Loading..."):
            try:
                r = requests.get(
                    f"{API_BASE_URL}/recommend/{uid}", params={"top_k": k}, timeout=30
                )
                if r.status_code == 200:
                    data = r.json()
                    st.success(f"Top {data['top_k']} for User {data['user_id']}")
                    for i, m in enumerate(data["recommendations"], 1):
                        cols = st.columns([3, 1])
                        cols[0].write(f"**#{i}** {m['title']}")
                        cols[0].write(f"*{m['genres']}*")
                        cols[1].write(f"Score: {m['score']:.3f}")
                        st.divider()
                else:
                    st.error(r.json().get("detail", "Error"))
            except Exception as e:
                st.error(f"Connection error: {e}")

with tab2:
    st.header("Similar Movies")
    mid = st.number_input("Movie ID", 1, 150, 1, key="mid")
    k2 = st.slider("Similar count", 3, 20, 5, key="k2")

    if st.button("Find Similar", type="primary"):
        with st.spinner("Loading..."):
            try:
                r = requests.get(
                    f"{API_BASE_URL}/similar/{mid}", params={"top_k": k2}, timeout=30
                )
                if r.status_code == 200:
                    data = r.json()
                    st.success(f"Similar to {data['movie_title']}")
                    for i, m in enumerate(data["similar_movies"], 1):
                        cols = st.columns([3, 1])
                        cols[0].write(f"**#{i}** {m['title']}")
                        cols[0].write(f"*{m['genres']}*")
                        cols[1].write(f"Similarity: {m['similarity']:.3f}")
                        st.divider()
                else:
                    st.error(r.json().get("detail", "Error"))
            except Exception as e:
                st.error(f"Connection error: {e}")

with tab3:
    st.header("Browse by Genre")
    genres = fetch_genres()
    g = (
        st.selectbox("Genre", genres or ["Action"])
        if genres
        else st.text_input("Genre", "Action")
    )
    k3 = st.slider("Count", 5, 50, 10, key="k3")
    mr = st.slider("Min ratings", 0, 200, 20, key="mr")

    if st.button("Show Movies", type="primary"):
        with st.spinner("Loading..."):
            try:
                r = requests.get(
                    f"{API_BASE_URL}/category/{g}",
                    params={"top_k": k3, "min_ratings": mr},
                    timeout=30,
                )
                if r.status_code == 200:
                    data = r.json()
                    st.success(
                        f"Top {data['top_k']} in {data['genre']} ({data['total_movies_in_genre']} movies)"
                    )
                    for i, m in enumerate(data["movies"], 1):
                        cols = st.columns([3, 1, 1])
                        cols[0].write(f"**#{i}** {m['title']}")
                        cols[0].write(f"*{m['genres']}*")
                        cols[1].write(f"Avg: {m['avg_rating']:.1f}")
                        cols[2].write(f"Ratings: {m['rating_count']}")
                        st.divider()
                else:
                    st.error(r.json().get("detail", "Error"))
            except Exception as e:
                st.error(f"Connection error: {e}")

st.sidebar.header("About")
st.sidebar.info("NCF model trained on MovieLens 1M dataset.")

try:
    r = requests.get(f"{API_BASE_URL}/", timeout=3)
    if r.status_code == 200:
        st.sidebar.success("API connected")
except:
    st.sidebar.error("API offline")

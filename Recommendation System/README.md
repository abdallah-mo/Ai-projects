# Movie Recommendation System

![CI](https://github.com/abdallah-mo/Ai-projects/actions/workflows/ci-recommendation.yml/badge.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?logo=tensorflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.136-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.54-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)

A deep learning-based movie recommendation system using **Neural Collaborative Filtering (NCF)** with a **FastAPI** backend and **Streamlit** frontend. Trained on the **MovieLens 1M** dataset.

## Architecture

```
User → FastAPI Backend → NCF Model → Recommendations
                              ↓
                     Streamlit Frontend
```

The NCF model combines two collaborative filtering approaches:
- **GMF (Generalized Matrix Factorization)** — learns user-item interactions via element-wise product
- **MLP (Multi-Layer Perceptron)** — learns non-linear user-item interactions via dense layers

Final prediction = `sigmoid(GMF_output + MLP_output)`

## Project Structure

```
├── api/
│   └── main.py              # FastAPI application (REST endpoints)
├── data/
│   ├── download.py           # MovieLens 1M downloader
│   └── real_movies.py        # Fallback real movie dataset
├── frontend/
│   └── app.py                # Streamlit UI
├── models/
│   └── ncf_final.keras       # Trained NCF model
├── src/
│   ├── preprocessing.py      # Data loading & negative sampling
│   ├── model.py              # NCF model definition (Keras)
│   ├── train.py              # Training loop
│   ├── evaluate.py           # Hit Rate, NDCG, Precision, Recall
│   ├── recommender.py        # Personalized recommendations
│   └── genre_recommender.py  # Top movies by genre
├── tests/
│   ├── test_api.py           # API endpoint tests
│   ├── test_model.py         # Model tests
│   └── test_preprocessing.py # Data processing tests
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

## Features

- **Personalized Recommendations** — top-N movie suggestions for any user
- **Similar Movies** — find movies with similar embeddings
- **Genre Browsing** — top movies by genre, sorted by popularity
- **REST API** — FastAPI with automatic OpenAPI docs at `/docs`
- **Interactive UI** — Streamlit frontend with 3 tabs

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Deep Learning | TensorFlow 2.21 / Keras 3.14 |
| Backend | FastAPI 0.136 |
| Frontend | Streamlit 1.54 |
| Dataset | MovieLens 1M (1M ratings, 3,900+ movies) |
| Metrics | Hit Rate@10, NDCG@10 |

## Setup & Usage

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the model

```bash
python src/train.py
```

### 3. Start the API

```bash
uvicorn api.main:app --port 8000
```

### 4. Start the frontend (new terminal)

```bash
streamlit run frontend/app.py --server.port 8501
```

Open **http://localhost:8501** in your browser.

### Docker

```bash
docker-compose up --build
```

## API Endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /` | API info |
| `GET /recommend/{user_id}?top_k=10` | Recommendations for a user |
| `GET /similar/{movie_id}?top_k=5` | Similar movies |
| `GET /category/{genre}?top_k=10` | Movies by genre |
| `GET /genres` | List all genres |

## Performance

- **Loss:** 0.246 (train), 0.787 (validation)
- **Hit Rate@10:** competitive with published NCF results on MovieLens 1M
- Training uses binary cross-entropy with negative sampling (4:1 negative:positive ratio)

## License

MIT

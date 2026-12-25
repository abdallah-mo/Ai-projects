# Movie Recommendation System

> [Standalone repository](https://github.com/abdallah-mo/movie-recommendation-system) · Please use it for new work and issues. This directory preserves the original project path. The historical model file has no verified evaluation record.

[![Movie ranking](https://github.com/abdallah-mo/Ai-projects/actions/workflows/ci-recommendation.yml/badge.svg)](https://github.com/abdallah-mo/Ai-projects/actions/workflows/ci-recommendation.yml)

Explore three recommendation strategies: personalized neural ranking, similar items by embedding cosine similarity, and popular titles within a genre. FastAPI serves the results to a Streamlit client.

```mermaid
flowchart LR
  D[MovieLens 1M] --> P[Preprocessing and ID maps]
  P --> N[GMF and MLP training]
  N --> E[Held-out ranking metrics]
  N --> M[Local Keras model]
  M --> A[FastAPI]
  D --> G[Genre popularity] --> A
  A --> U[Streamlit]
```

## Quick start · Python 3.11

In a fresh virtual environment in this directory:

```sh
python -m pip install -r requirements.txt
python -m pytest tests -q
```

The tests create tiny synthetic ratings and a temporary Keras model, including API startup, exclusion of seen positives, response limits, training shape and a hand-computed ranking check. No dataset download or external keys required.

## Optional application workflow

Review the [MovieLens 1M terms](https://grouplens.org/datasets/movielens/1m/) first. `data/download.py` expects `ratings.dat`, `movies.dat` and `users.dat` in `data/ml-1m/` and attempts a download if incomplete. Never redistribute the data. Training and full serving require additional time and resources.

1. `python -m src.train` builds a local `models/ncf_final.keras`. Use trusted weights trained on the same ID mapping. Rebuild after changing data.
2. `python -m uvicorn api.main:app` serves `/docs`, `/genres`, `/category/Action`, `/recommend/1` and `/similar/1`. Personalized and similarity endpoints return 503 without weights.
3. In another shell run `python -m streamlit run frontend/app.py`. `API_BASE_URL` defaults to `http://localhost:8000`. Compose uses `http://api:8000` internally. `docker compose config --quiet` validates configuration; `docker compose up --build` starts both services locally after setup. No container runtime performance claim.

## How scores are defined

`src/preprocessing.py` maps sorted IDs from all ratings. Positives are ratings ≥4. Deduplicate user–item positives, keeping the latest; order by timestamp then item index. For users with at least three positives reserve the last for test, penultimate for validation, earlier positives for training. Sample up to five other items per eligible user without replacement (seed 42), one for validation and up to four for training. Lower ratings can be negatives. `src/train.py` uses validation loss for early stopping.

`src/evaluate.py` ranks the full mapped catalog excluding earlier positives. Macro-average user metrics at K=10: Hit Rate indicates whether the held-out item appears; Recall is the fraction of held-out positives recovered (identical here); NDCG gives `1/log2(rank+1)` for a hit at one-based rank and zero otherwise. Catalog IDs include future observations; this is a retrospective warm-user protocol. No cold-start performance is established.

**Evidence pending:** no verified MovieLens scores. Compare with a training-only popularity baseline using identical candidates and record dataset and weights checksums, code revision, eligible user count, environment and seeds before reporting results. Synthetic assertions validate arithmetic only. MIT applies to repository code, separately from data and model terms.

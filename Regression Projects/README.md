# Calories Burnt Prediction

> [Standalone repository](https://github.com/abdallah-mo/calories-burnt-prediction) · Use it for new work and issues. This directory remains available for existing links and history.

[![Calorie regression](https://github.com/abdallah-mo/Ai-projects/actions/workflows/ci-calories.yml/badge.svg)](https://github.com/abdallah-mo/Ai-projects/actions/workflows/ci-calories.yml)

Compare seven regression pipelines for estimating calories from exercise measurements. The Streamlit app supports data inspection, model selection, predictions and residual plots. Educational use only; estimates cannot guide clinical decisions.

```mermaid
flowchart LR
  A[exercise.csv] --> C[Validate and join by User_ID]
  B[calories.csv] --> C
  C --> D[80 percent train]
  D --> E[Scaling inside five-fold grid search]
  E --> F[Select by training CV R2]
  C --> G[20 percent holdout]
  F --> H[Evaluate and display]
  G --> H
  F --> I[Local trusted model for prediction]
```

## Quick start · Python 3.11

Run from this directory inside a fresh virtual environment:

```sh
python -m pip install -r requirements.txt pytest
python -m pytest tests -q
python -m streamlit run streamlit_app.py
```

Tests use synthetic CSVs. For the app, obtain [the exercise and calorie tables](https://www.kaggle.com/datasets/fmendes/fmendesdat263xdemos) under their own terms. Place both beside the app under `data/`, or point `CALORIES_DATA_DIR` to their directory. Do not commit personal records or trained models.

| File | Required columns |
| --- | --- |
| `exercise.csv` | `User_ID,Gender,Age,Height,Weight,Duration,Heart_Rate,Body_Temp` |
| `calories.csv` | `User_ID,Calories` |

`calorie_data.py` requires complete one-to-one IDs, finite numeric measurements and the source dataset's binary male/female encoding. This limits generalization. On **Train Model**, start training to create `best_model.pkl` beside the app. Load only your own trusted model: pickle files can execute code. Retrain after changing datasets.

## Evaluation

Seed 42 for the split and randomized estimators. Compare linear regression, Ridge, Lasso, SVR, decision tree, random forest and XGBoost. Select by mean training-fold R² and report held-out R², MSE and RMSE. The additional full-data CV display is exploratory. Historical documentation reported XGBoost R² 0.984 and RMSE 3.5; those figures have **not** been independently reproduced and predate this selection procedure. Record data checksums and compare against linear regression on a fixed holdout before making performance claims.

MIT covers original code. Dataset rights are separate.

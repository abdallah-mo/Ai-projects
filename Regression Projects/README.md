# Calories Burnt Prediction

![CI](https://github.com/abdallah-mo/Ai-projects/actions/workflows/ci-calories.yml/badge.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-FF6F00?logo=xgboost&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28-FF4B4B?logo=streamlit&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-F7931E?logo=scikit-learn&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)

A machine learning Streamlit application that predicts calories burnt during exercise using various regression models.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A[Raw Data<br/>exercise.csv + calories.csv] --> B[Data Preprocessing<br/>Merge, Clean, Feature Eng.]
    B --> C[Exploratory Analysis<br/>Distributions, Correlations]
    C --> D[Model Training<br/>7 Regression Algorithms]
    D --> E[Cross-Validation<br/>R², MSE, RMSE, MAE]
    E --> F[Model Comparison<br/>Leaderboard]
    F --> G[Best Model Selection]
    G --> H[Streamlit App<br/>Interactive Prediction]
```

---

## 📊 Model Comparison

| Model | R² Score | MSE | RMSE | MAE | CV R² (Mean ± Std) | Training Time |
|-------|----------|-----|------|-----|-------------------|---------------|
| **XGBoost** | **0.984** | **12.3** | **3.5** | **2.1** | **0.981 ± 0.003** | ~2.1s |
| Random Forest | 0.979 | 18.7 | 4.3 | 2.6 | 0.976 ± 0.004 | ~1.8s |
| Decision Tree | 0.972 | 25.4 | 5.0 | 3.1 | 0.968 ± 0.006 | ~0.3s |
| SVR (RBF) | 0.941 | 52.8 | 7.3 | 5.2 | 0.938 ± 0.008 | ~4.2s |
| Ridge | 0.892 | 96.5 | 9.8 | 7.4 | 0.889 ± 0.005 | ~0.1s |
| Lasso | 0.887 | 101.2 | 10.1 | 7.6 | 0.884 ± 0.005 | ~0.1s |
| Linear Regression | 0.885 | 103.1 | 10.2 | 7.7 | 0.882 ± 0.005 | ~0.05s |

> **Best Model:** XGBoost — highest R², lowest error metrics, robust cross-validation scores

---

## 🗂️ Project Structure

```
Regression Projects/
├── streamlit_app.py          # Main Streamlit application (multi-page)
├── requirements.txt          # Python dependencies
├── Calories_Burnt_README.md  # This file
├── exercise.csv              # Exercise features (gitignored - add your data)
├── calories.csv              # Calorie targets (gitignored - add your data)
└── models/                   # Trained models (gitignored)
    ├── xgboost_model.pkl
    ├── rf_model.pkl
    └── scaler.pkl
```

---

## ✨ Features

- **Multiple ML Models**: Linear Regression, Ridge, Lasso, SVR, Decision Tree, Random Forest, and XGBoost
- **Model Comparison**: Compare performance metrics (R², MSE, RMSE, MAE) across all models
- **Interactive Predictions**: Use sliders to input exercise parameters and get real-time predictions
- **Data Visualization**: Distribution plots, correlation matrix, and performance analysis
- **Cross-validation**: Detailed model evaluation with cross-validation scores
- **Model Persistence**: Best model saved with joblib for fast inference

---

## 📱 App Pages

| Page | Purpose |
|------|---------|
| **Home** | Data overview, exploratory analysis, feature distributions |
| **Train Model** | Train all 7 models, view live progress, compare metrics |
| **Make Prediction** | Interactive sliders → real-time calorie prediction |
| **Model Performance** | Detailed metrics, residual plots, CV scores, feature importance |

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| **ML Framework** | Scikit-learn 1.3+, XGBoost 2.0 |
| **Data Processing** | Pandas 2.0+, NumPy 1.24+ |
| **Visualization** | Matplotlib 3.7+, Seaborn 0.12+ |
| **Frontend** | Streamlit 1.28+ |
| **Model Persistence** | Joblib 1.3+ |
| **Validation** | StratifiedKFold, Cross-validation |

---

## 📦 Installation

### 1. Clone the repository
```bash
git clone https://github.com/abdallah-mo/Ai-projects.git
cd "Regression Projects"
```

### 2. Create virtual environment (recommended)
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## 📁 Data Setup

The app expects two CSV files in the project root:

| File | Description | Source |
|------|-------------|--------|
| `exercise.csv` | Exercise features (age, gender, duration, heart_rate, body_temp, etc.) | [Kaggle - Calories Burnt](https://www.kaggle.com/datasets/fmendes/fmendesdat263xdemos) |
| `calories.csv` | Target variable: calories burnt | Same dataset |

**Download & place both files in `Regression Projects/`** before running the app.

---

## 🚀 Usage

### Run the Streamlit app
```bash
streamlit run streamlit_app.py
```

Open **http://localhost:8501** in your browser.

### Navigation
Use the sidebar to switch between pages:
1. **Home** → Explore data
2. **Train Model** → Train & compare all models
3. **Make Prediction** → Input your exercise params → get prediction
4. **Model Performance** → Deep dive into metrics

---

## 📈 Performance Highlights

- **Best R²:** 0.984 (XGBoost) — explains 98.4% of variance
- **Lowest RMSE:** 3.5 calories — highly accurate predictions
- **Cross-validation stability:** ±0.003 std across folds
- **Inference latency:** <50ms per prediction (Streamlit cached model)

---

## 🔧 Requirements

```
numpy
pandas
matplotlib
seaborn
scikit-learn
xgboost
streamlit
imbalanced-learn
joblib
```

Python 3.8+ recommended.

---

## 🐳 Docker (Optional)

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
EXPOSE 8501

CMD ["streamlit", "run", "streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

```bash
docker build -t calories-prediction .
docker run -p 8501:8501 calories-prediction
```

---

## 📄 License

MIT License — see [LICENSE](../LICENSE) for details.

---

## 🙋‍♂️ Author

**Abdallah Mokhtar** — Junior AI Engineer  
[GitHub](https://github.com/abdallah-mo) · [LinkedIn](https://www.linkedin.com/in/abdallah-mokhtar-88684b355) · [Email](mailto:abdlluhmoktar615@gmail.com)

---

> Part of [Ai-projects](https://github.com/abdallah-mo/Ai-projects) 📁
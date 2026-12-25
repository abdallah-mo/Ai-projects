# Applied AI projects

Python projects by [Abdullah Mokhtar](https://github.com/abdallah-mo). Each directory has its own environment, tests and evidence notes. Start with the synthetic checks before supplying data.

## Where to start

Use [Movie Recommendation System](https://github.com/abdallah-mo/movie-recommendation-system) and [Calories Burnt Prediction](https://github.com/abdallah-mo/calories-burnt-prediction) for current development and new issues. Both include source provenance. [Smart Traffic Analyzer](smart-traffic-analyzer/README.md) stays here.

## Original directories and checks

| Project | What to inspect | Checks |
| --- | --- | --- |
| [Smart Traffic Analyzer](smart-traffic-analyzer/README.md) | Virtual-line counting and scene-specific speed calibration | [![Traffic](https://github.com/abdallah-mo/Ai-projects/actions/workflows/ci-traffic.yml/badge.svg)](https://github.com/abdallah-mo/Ai-projects/actions/workflows/ci-traffic.yml) |
| [Movie Recommendation System](Recommendation%20System/README.md) | Temporal holdout, neural ranking, FastAPI and Streamlit | [![Movies](https://github.com/abdallah-mo/Ai-projects/actions/workflows/ci-recommendation.yml/badge.svg)](https://github.com/abdallah-mo/Ai-projects/actions/workflows/ci-recommendation.yml) |
| [Calories Burnt Prediction](Regression%20Projects/README.md) | Paired CSV validation and model selection by cross-validation | [![Regression](https://github.com/abdallah-mo/Ai-projects/actions/workflows/ci-calories.yml/badge.svg)](https://github.com/abdallah-mo/Ai-projects/actions/workflows/ci-calories.yml) |

This repository preserves the original project history. The traffic baseline remains maintained here. Older movie weights in this history have no verified training record; use the synthetic tests or retrain locally on authorized data. CI checks software behavior. Model benchmarks require separate evidence.

Related: [AI Experiment Auditor](https://github.com/abdallah-mo/ai-experiment-auditor) checks local experiment bundles without loading a model. [Learning Experiments](https://github.com/abdallah-mo/learning-experiments) contains the earlier notebooks.

[Contribution guide](CONTRIBUTING.md) · [MIT license](LICENSE)

# Contributing

Use Python 3.11 in a separate virtual environment per project. Follow the project README and run the matching workflow commands locally. Install `black==26.12.0 isort==9.0.2 flake8==7.5.0 pytest pytest-cov` for development.

```sh
python -m flake8 . --select=E9,F --statistics
python -m black --check .
python -m isort --profile black --check-only .
python -m pytest tests -q --cov=.
```

Submit a focused PR describing the observed behavior, synthetic regression fixture and checks run. Keep raw datasets, private paths, model files and experiment outputs outside Git. Separate measured model results from test assertions.

In the original monorepo's movie folder, target `src tests api frontend data/download.py` for lint, formatting and imports. The dormant legacy sample catalog is retained there for history and is no longer a fallback.

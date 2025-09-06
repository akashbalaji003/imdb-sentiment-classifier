# CONTRIBUTING.md — How to Work on This Project

Thanks for improving the IMDB Sentiment Classifier!

## Setup

1. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .\.venv\Scripts\Activate.ps1
   pip install -r backend/requirements.txt
   ```
2. Put the dataset at `data/raw/IMDB Dataset.csv`.
3. Preprocess & train once:
   ```bash
   python backend/data_processing.py
   python backend/train_model.py
   ```

## Code Style

- Python: follow PEP8; keep functions small; prefer pure functions for preprocessing.
- Use type hints and docstrings.
- Add/modify tests in `tests/`; run them locally before committing.

## Branching & Commits

- `main`: stable branch.
- Feature branches: `feat/<name>`; bugfixes: `fix/<name>`.
- Write clear commit messages (“what” & “why”).

## Pull Requests

- Describe the change and motivation.
- Include screenshots for UI changes.
- Ensure tests pass locally and artifacts load (`api.py` boot test).

## Roadmap ideas

- Pipeline unification (vectorizer + model)
- Model comparisons (SVM, NB, DistilBERT)
- Report generation & dashboards
- Dockerization & deployment examples

# backend/train_model.py
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import classification_report, roc_auc_score
from scipy.stats import loguniform

PROCESSED = Path("data/processed")
MODEL_DIR = Path("model")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

def load_data():
    X_train = sparse.load_npz(PROCESSED / "X_train_tfidf.npz")
    X_test = sparse.load_npz(PROCESSED / "X_test_tfidf.npz")
    y_train = pd.read_csv(PROCESSED / "y_train.csv", header=None)[0].values
    y_test = pd.read_csv(PROCESSED / "y_test.csv", header=None)[0].values
    return X_train, X_test, y_train, y_test

def main():
    X_train, X_test, y_train, y_test = load_data()

    base = LogisticRegression(max_iter=2000, solver="liblinear")  # good for sparse + small-ish C grid

    param_distributions = {
        "C": loguniform(1e-3, 1e2),  # explore 0.001 to 100
        "penalty": ["l1", "l2"]
    }

    search = RandomizedSearchCV(
        estimator=base,
        param_distributions=param_distributions,
        n_iter=20,
        scoring="f1_macro",
        cv=5,
        n_jobs=-1,
        verbose=1,
        random_state=42
    )

    search.fit(X_train, y_train)

    best = search.best_estimator_
    print("Best params:", search.best_params_)

    # Evaluate
    y_pred = best.predict(X_test)
    print(classification_report(y_test, y_pred, digits=4))

    # If model supports predict_proba, compute ROC-AUC (optional)
    try:
        proba = best.predict_proba(X_test)
        # Convert labels to 0/1 for AUC in case they are strings
        y_true = (y_test == "positive").astype(int)
        auc = roc_auc_score(y_true, proba[:, 1])
        print(f"ROC-AUC (positive class): {auc:.4f}")
    except Exception:
        pass

    # Save
    out_path = MODEL_DIR / "best_sentiment_model.pkl"
    joblib.dump(best, out_path)
    print(f"Saved model → {out_path}")

if __name__ == "__main__":
    main()
# backend/train_model.py
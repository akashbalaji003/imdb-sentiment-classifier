# backend/data_processing.py
import re
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy import sparse
import joblib

DATA_RAW = Path("data/raw/IMDB Dataset.csv")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def clean_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.lower()
    # strip HTML tags like <br />
    s = re.sub(r"<[^>]+>", " ", s)
    # remove urls
    s = re.sub(r"http\S+|www\.\S+", " ", s)
    # keep letters/numbers/punct basics
    s = re.sub(r"[^a-z0-9'?!.,;:\s]", " ", s)
    # collapse spaces
    s = re.sub(r"\s+", " ", s).strip()
    return s

def main():
    if not DATA_RAW.exists():
        raise FileNotFoundError(f"Missing dataset at {DATA_RAW}")
    df = pd.read_csv(DATA_RAW)
    assert {"review", "sentiment"} <= set(df.columns), "CSV must have 'review' and 'sentiment' columns"

    df["review_clean"] = df["review"].apply(clean_text)
    X = df["review_clean"].values
    y = df["sentiment"].values  # 'positive'/'negative'

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # save features + labels + vectorizer
    sparse.save_npz(OUT_DIR / "X_train_tfidf.npz", X_train_tfidf)
    sparse.save_npz(OUT_DIR / "X_test_tfidf.npz", X_test_tfidf)
    pd.Series(y_train).to_csv(OUT_DIR / "y_train.csv", index=False, header=False)
    pd.Series(y_test).to_csv(OUT_DIR / "y_test.csv", index=False, header=False)
    joblib.dump(vectorizer, OUT_DIR / "tfidf_vectorizer.pkl")

    print("Preprocessing complete. Files written to data/processed/")

if __name__ == "__main__":
    main()
# backend/data_processing.py
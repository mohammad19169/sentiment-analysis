"""Classical baselines: Multinomial Naive Bayes and TF-IDF + Logistic Regression."""
from __future__ import annotations
import logging
import pickle
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from ..config import CFG, MODEL_DIR
from ..preprocessor import preprocess

log = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
def _to_text_array(df: pd.DataFrame, *, do_preprocess: bool) -> np.ndarray:
    if do_preprocess:
        log.info("Preprocessing %d rows ...", len(df))
        return df["text"].map(preprocess).values
    return df["text"].values


# -----------------------------------------------------------------------------
def train_nb(train_df: pd.DataFrame, *, do_preprocess: bool = True) -> Pipeline:
    """Multinomial Naive Bayes on raw Bag-of-Words features."""
    X = _to_text_array(train_df, do_preprocess=do_preprocess)
    y = train_df["label"].values
    pipe = Pipeline([
        ("bow", CountVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.95)),
        ("clf", MultinomialNB(alpha=0.3)),
    ])
    log.info("Fitting MultinomialNB ...")
    pipe.fit(X, y)
    return pipe


def train_lr(train_df: pd.DataFrame, *, do_preprocess: bool = False) -> Pipeline:
    """TF-IDF + Logistic Regression (strong classical baseline)."""
    X = _to_text_array(train_df, do_preprocess=do_preprocess)
    y = train_df["label"].values
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=CFG.tfidf.ngram_range,
            min_df=CFG.tfidf.min_df,
            max_df=CFG.tfidf.max_df,
            sublinear_tf=CFG.tfidf.sublinear_tf,
            stop_words=CFG.tfidf.stop_words,
            max_features=CFG.tfidf.max_features,
        )),
        ("clf", LogisticRegression(
            C=CFG.lr.C,
            max_iter=CFG.lr.max_iter,
            solver=CFG.lr.solver,
            n_jobs=CFG.lr.n_jobs,
        )),
    ])
    log.info("Fitting TF-IDF + LogisticRegression ...")
    pipe.fit(X, y)
    return pipe


# -----------------------------------------------------------------------------
def save_pickle(model, name: str) -> Path:
    path = Path(MODEL_DIR) / f"{name}.pkl"
    with path.open("wb") as fh:
        pickle.dump(model, fh)
    log.info("Saved %s", path)
    return path


def load_pickle(name: str):
    path = Path(MODEL_DIR) / f"{name}.pkl"
    with path.open("rb") as fh:
        return pickle.load(fh)


def predict_proba(pipe: Pipeline, text: str) -> Tuple[int, float]:
    """Return (label_id, confidence) for a single input."""
    proba = pipe.predict_proba([text])[0]
    idx = int(np.argmax(proba))
    return idx, float(proba[idx])


# -----------------------------------------------------------------------------
if __name__ == "__main__":
    from ..data_loader import make_sample
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    sample = make_sample(400)
    pipe = train_lr(sample)
    print("Demo prediction :", predict_proba(pipe, "I really enjoyed this movie!"))

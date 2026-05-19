"""Lightweight smoke tests — fast, no network or GPU required."""
import pandas as pd

from src.preprocessor import clean, preprocess
from src.models.baseline import train_lr, train_nb, predict_proba
from src.evaluate import evaluate


def _toy_df(n: int = 60) -> pd.DataFrame:
    pos = ["This film was absolutely fantastic and wonderful!"] * (n // 2)
    neg = ["A terrible boring waste of time. The worst movie ever."] * (n // 2)
    return pd.DataFrame({"text": pos + neg,
                         "label": [1] * (n // 2) + [0] * (n // 2)})


def test_clean_strips_html_and_lowercases():
    assert clean("<b>HELLO</b> world!!!").strip() == "hello world"


def test_preprocess_returns_non_empty():
    out = preprocess("This is an absolutely amazing movie experience")
    assert len(out) > 0 and out == out.lower()


def test_nb_and_lr_train_and_predict():
    df = _toy_df()
    nb = train_nb(df,  do_preprocess=False)
    lr = train_lr(df,  do_preprocess=False)
    for pipe in (nb, lr):
        label, conf = predict_proba(pipe, "wonderful and brilliant film")
        assert label == 1 and 0.5 <= conf <= 1.0
        label, conf = predict_proba(pipe, "awful and boring movie")
        assert label == 0 and 0.5 <= conf <= 1.0


def test_evaluate_returns_scores_in_range():
    df = _toy_df()
    pipe = train_lr(df, do_preprocess=False)
    y_pred = pipe.predict(df["text"])
    y_prob = pipe.predict_proba(df["text"])[:, 1]
    rep = evaluate("smoke", df["label"], y_pred, y_prob)
    assert 0.0 <= rep.accuracy <= 1.0
    assert 0.0 <= rep.f1       <= 1.0

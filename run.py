"""End-to-end orchestrator: train, evaluate and report any combination of models.

Examples
--------
    python run.py --models nb lr --train --eval
    python run.py --models distilbert --train --epochs 3
    python run.py --models all --eval
"""
from __future__ import annotations
import argparse
import logging
from pathlib import Path

import numpy as np

from src.config       import MODEL_DIR
from src.data_loader  import load_imdb
from src.evaluate     import evaluate, plot_confusion, plot_roc, summarize
from src.models.baseline    import (load_pickle, predict_proba, save_pickle,
                                    train_lr, train_nb)


ALL_MODELS = ("nb", "lr", "bilstm", "distilbert")


# -----------------------------------------------------------------------------
def _ensure(model_key: str, train_df, eval_df, *, do_train: bool, epochs: int):
    """Train (if requested) and return a callable predictor + proba."""
    if model_key == "nb":
        path = Path(MODEL_DIR) / "nb.pkl"
        if do_train or not path.exists():
            pipe = train_nb(train_df, do_preprocess=False)
            save_pickle(pipe, "nb")
        else:
            pipe = load_pickle("nb")
        return pipe.predict, pipe.predict_proba

    if model_key == "lr":
        path = Path(MODEL_DIR) / "lr.pkl"
        if do_train or not path.exists():
            pipe = train_lr(train_df)
            save_pickle(pipe, "lr")
        else:
            pipe = load_pickle("lr")
        return pipe.predict, pipe.predict_proba

    if model_key == "bilstm":
        from src.models.bilstm import train_bilstm
        if do_train:
            train_bilstm(train_df, eval_df, epochs=epochs)
        raise NotImplementedError("BiLSTM evaluation hook is left as an exercise; "
                                  "see src/models/bilstm.py for the trainer.")

    if model_key == "distilbert":
        from src.models.transformer import predict_transformer, train_transformer
        out_dir = Path(MODEL_DIR) / "distilbert-imdb"
        if do_train or not out_dir.exists():
            train_transformer(train_df, eval_df, epochs=epochs)

        def predict(texts):
            return np.array([predict_transformer(t, out_dir)[0] for t in texts])

        def proba(texts):
            arr = []
            for t in texts:
                idx, score = predict_transformer(t, out_dir)
                # turn (label, score) back into [neg_p, pos_p]
                arr.append([1 - score, score] if idx == 1 else [score, 1 - score])
            return np.array(arr)

        return predict, proba

    raise ValueError(f"Unknown model {model_key}")


# -----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["lr"],
                    help="any of: nb lr bilstm distilbert all")
    ap.add_argument("--train", action="store_true", help="retrain even if cached")
    ap.add_argument("--eval",  action="store_true", help="evaluate on test split")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--sample", type=int, default=None,
                    help="use only N rows of train/test (debug)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    train_df, test_df = load_imdb()
    if args.sample:
        train_df = train_df.sample(args.sample, random_state=0).reset_index(drop=True)
        test_df  = test_df.sample(args.sample,  random_state=0).reset_index(drop=True)

    models = ALL_MODELS if "all" in args.models else args.models

    reports, roc_curves = [], {}
    for m in models:
        predict_fn, proba_fn = _ensure(m, train_df, test_df,
                                       do_train=args.train, epochs=args.epochs)
        if not args.eval:
            continue
        y_pred = predict_fn(test_df["text"].values)
        y_prob = proba_fn(test_df["text"].values)[:, 1]
        rep = evaluate(m, test_df["label"].values, y_pred, y_prob)
        reports.append(rep)
        plot_confusion(m, test_df["label"].values, y_pred)
        roc_curves[m] = (test_df["label"].values, y_prob)

    if reports:
        df = summarize(reports)
        print("\nEvaluation summary:\n", df.to_string(index=False))
        plot_roc(roc_curves)


if __name__ == "__main__":
    main()

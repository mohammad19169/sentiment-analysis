"""Interactive command-line demo for the sentiment-analysis system.

Usage
-----
    python -m src.cli
    python -m src.cli --model lr
    python -m src.cli --text "the movie was painfully boring"
"""
from __future__ import annotations
import argparse
import logging
from pathlib import Path

from .config import MODEL_DIR
from .models.baseline import load_pickle, predict_proba


# -----------------------------------------------------------------------------
def _bar(score: float, width: int = 30) -> str:
    filled = int(round(score * width))
    return "█" * filled + "░" * (width - filled)


def _predict(text: str, model_name: str):
    if model_name == "distilbert":
        from .models.transformer import predict_transformer
        return predict_transformer(text, Path(MODEL_DIR) / "distilbert-imdb")
    pipe = load_pickle(model_name)
    return predict_proba(pipe, text)


def main() -> None:
    p = argparse.ArgumentParser(description="Interactive sentiment-analysis demo")
    p.add_argument("--model", default="lr",
                   choices=["nb", "lr", "distilbert"],
                   help="model artefact to load (default: lr)")
    p.add_argument("--text", help="run a single prediction and exit")
    args = p.parse_args()

    logging.basicConfig(level=logging.WARNING)

    if args.text:
        label, score = _predict(args.text, args.model)
        verdict = "POSITIVE" if label == 1 else "NEGATIVE"
        print(f"{verdict}  ({score:.3f})  {_bar(score)}")
        return

    print("Sentiment-Analysis interactive demo (Ctrl-D to quit)")
    print(f"  model = {args.model}")
    while True:
        try:
            text = input("\n>>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            return
        if not text:
            continue
        label, score = _predict(text, args.model)
        verdict = "POSITIVE" if label == 1 else "NEGATIVE"
        print(f"  {verdict}  conf={score:.3f}  {_bar(score)}")


if __name__ == "__main__":
    main()

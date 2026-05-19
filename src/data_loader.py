"""IMDB-50k loader.

Pulls the official ``stanfordnlp/imdb`` split from Hugging Face Datasets,
caches it locally in ``./data`` and exposes pandas DataFrames.

Citation
--------
Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y. & Potts, C.
"Learning Word Vectors for Sentiment Analysis."  ACL, 2011.
"""
from __future__ import annotations
import logging
from pathlib import Path

import pandas as pd

from .config import DATA_DIR, CFG

log = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
def load_imdb(use_cache: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load IMDB-50k as two DataFrames: train (25k) and test (25k).

    Each row has ``text`` (str) and ``label`` (0 = negative, 1 = positive).
    Falls back to a local CSV cache so the network is hit at most once.
    """
    train_csv = Path(DATA_DIR) / "imdb_train.csv"
    test_csv  = Path(DATA_DIR) / "imdb_test.csv"

    if use_cache and train_csv.exists() and test_csv.exists():
        log.info("Loading IMDB from local cache %s", DATA_DIR)
        return pd.read_csv(train_csv), pd.read_csv(test_csv)

    log.info("Fetching IMDB from Hugging Face (stanfordnlp/imdb)...")
    from datasets import load_dataset
    ds = load_dataset("stanfordnlp/imdb")
    df_train = pd.DataFrame(ds["train"])
    df_test  = pd.DataFrame(ds["test"])

    # The HF dataset uses {"text": str, "label": int}
    df_train.to_csv(train_csv, index=False)
    df_test.to_csv(test_csv,  index=False)
    log.info("Cached %d train / %d test rows to %s",
             len(df_train), len(df_test), DATA_DIR)
    return df_train, df_test


# -----------------------------------------------------------------------------
def make_sample(n: int = 200, seed: int = 0) -> pd.DataFrame:
    """Return a small balanced sample (for unit tests / smoke runs)."""
    train, _ = load_imdb()
    pos = train[train.label == 1].sample(n // 2, random_state=seed)
    neg = train[train.label == 0].sample(n // 2, random_state=seed)
    return pd.concat([pos, neg]).sample(frac=1, random_state=seed).reset_index(drop=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    tr, te = load_imdb()
    print("Train:", tr.shape, "| label dist:", tr.label.value_counts().to_dict())
    print("Test :", te.shape, "| label dist:", te.label.value_counts().to_dict())
    print("\nSample review:\n", tr.iloc[0]["text"][:500], "...")

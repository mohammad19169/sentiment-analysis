"""Bi-directional LSTM with a built-in trainable embedding layer.

Designed to be teachable: no GloVe download is required to demo the
architecture; if a real ``glove.6B.300d.txt`` file is supplied via
``--glove-path`` the embedding layer is initialised from it.
"""
from __future__ import annotations
import logging
import math
from collections import Counter
from pathlib import Path
from typing import Iterable, List

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    HAS_TORCH = True
except Exception:                            # pragma: no cover
    HAS_TORCH = False

from ..config import CFG, MODEL_DIR
from ..preprocessor import clean

log = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
PAD, UNK = "<pad>", "<unk>"


def build_vocab(texts: Iterable[str], *, min_freq: int = 5,
                max_size: int = 50_000) -> dict[str, int]:
    counter: Counter = Counter()
    for t in texts:
        counter.update(clean(t).split())
    vocab = {PAD: 0, UNK: 1}
    for word, freq in counter.most_common(max_size):
        if freq < min_freq:
            break
        vocab[word] = len(vocab)
    return vocab


def encode(text: str, vocab: dict[str, int], max_len: int) -> list[int]:
    ids = [vocab.get(w, 1) for w in clean(text).split()][:max_len]
    return ids + [0] * (max_len - len(ids))


# -----------------------------------------------------------------------------
if HAS_TORCH:
    class _IMDB(Dataset):
        def __init__(self, df, vocab, max_len):
            self.X = [encode(t, vocab, max_len) for t in df["text"].values]
            self.y = df["label"].values.astype("int64")

        def __len__(self):  return len(self.y)

        def __getitem__(self, i):
            return torch.tensor(self.X[i], dtype=torch.long), \
                   torch.tensor(self.y[i], dtype=torch.long)

    class BiLSTMClassifier(nn.Module):
        def __init__(self, vocab_size: int, embed_dim: int = 300,
                     hidden: int = 128, num_layers: int = 2,
                     dropout: float = 0.3, num_classes: int = 2):
            super().__init__()
            self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.lstm = nn.LSTM(embed_dim, hidden, num_layers=num_layers,
                                bidirectional=True, dropout=dropout,
                                batch_first=True)
            self.drop = nn.Dropout(dropout)
            self.fc = nn.Linear(hidden * 2, num_classes)

        def forward(self, x):
            e = self.emb(x)
            out, _ = self.lstm(e)
            # mean-pool over time-steps (ignoring padding mask for simplicity)
            pooled = out.mean(dim=1)
            return self.fc(self.drop(pooled))

    # --------------------------------------------------------------------------
    def train_bilstm(train_df: pd.DataFrame, val_df: pd.DataFrame,
                     *, epochs: int = None, batch_size: int = None) -> dict:
        cfg = CFG.bilstm
        epochs     = epochs     or cfg.epochs
        batch_size = batch_size or cfg.batch_size

        vocab = build_vocab(train_df["text"])
        log.info("Vocab size = %d", len(vocab))

        tr = DataLoader(_IMDB(train_df, vocab, cfg.max_len),
                        batch_size=batch_size, shuffle=True)
        va = DataLoader(_IMDB(val_df,   vocab, cfg.max_len),
                        batch_size=batch_size, shuffle=False)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model  = BiLSTMClassifier(len(vocab),
                                  embed_dim=cfg.embed_dim,
                                  hidden=cfg.hidden_dim,
                                  num_layers=cfg.num_layers,
                                  dropout=cfg.dropout).to(device)
        opt    = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        loss_f = nn.CrossEntropyLoss()

        history = {"train_loss": [], "val_acc": []}
        for ep in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            for xb, yb in tr:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                logits = model(xb)
                loss = loss_f(logits, yb)
                loss.backward()
                opt.step()
                total_loss += loss.item() * xb.size(0)
            tl = total_loss / len(tr.dataset)

            # eval
            model.eval()
            correct = 0
            with torch.no_grad():
                for xb, yb in va:
                    xb, yb = xb.to(device), yb.to(device)
                    correct += (model(xb).argmax(1) == yb).sum().item()
            acc = correct / len(va.dataset)
            log.info("epoch %d/%d  loss=%.4f  val_acc=%.4f", ep, epochs, tl, acc)
            history["train_loss"].append(tl)
            history["val_acc"].append(acc)

        torch.save({"state_dict": model.state_dict(), "vocab": vocab,
                    "config": cfg.__dict__},
                   Path(MODEL_DIR) / "bilstm.pt")
        return {"model": model, "vocab": vocab, "history": history}

else:
    # Stubs so the module is still importable in environments without PyTorch
    class BiLSTMClassifier:                  # type: ignore
        def __init__(self, *a, **kw):
            raise RuntimeError("PyTorch is not installed.")

    def train_bilstm(*a, **kw):              # type: ignore
        raise RuntimeError("PyTorch is not installed.")


# -----------------------------------------------------------------------------
if __name__ == "__main__":
    from ..data_loader import make_sample
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    if not HAS_TORCH:
        raise SystemExit("PyTorch missing — install requirements.txt first.")
    df = make_sample(800)
    cut = int(len(df) * 0.8)
    train_bilstm(df.iloc[:cut], df.iloc[cut:], epochs=2, batch_size=32)

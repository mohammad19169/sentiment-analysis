"""Central configuration for paths, hyperparameters and class labels."""
from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path


ROOT      = Path(__file__).resolve().parents[1]
DATA_DIR  = ROOT / "data"
MODEL_DIR = ROOT / "models"
FIG_DIR   = ROOT / "figs"
LOG_DIR   = ROOT / "logs"

for _d in (DATA_DIR, MODEL_DIR, FIG_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)


LABEL2ID = {"negative": 0, "positive": 1}
ID2LABEL = {0: "negative", 1: "positive"}


@dataclass
class TFIDFConfig:
    ngram_range: tuple = (1, 2)
    min_df: int = 5
    max_df: float = 0.9
    sublinear_tf: bool = True
    stop_words: str = "english"
    max_features: int | None = 200_000


@dataclass
class LRConfig:
    C: float = 4.0
    max_iter: int = 1_000
    solver: str = "liblinear"
    n_jobs: int = -1


@dataclass
class BiLSTMConfig:
    embed_dim: int = 300
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.3
    max_len: int = 400
    batch_size: int = 64
    lr: float = 1e-3
    epochs: int = 5


@dataclass
class TransformerConfig:
    checkpoint: str = "distilbert-base-uncased"
    max_len: int = 256
    batch_size: int = 16
    eval_batch_size: int = 32
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    epochs: int = 3
    fp16: bool = True


@dataclass
class AppConfig:
    seed: int = 42
    test_size: float = 0.5         # IMDB ships pre-split 25k/25k
    tfidf: TFIDFConfig = field(default_factory=TFIDFConfig)
    lr: LRConfig = field(default_factory=LRConfig)
    bilstm: BiLSTMConfig = field(default_factory=BiLSTMConfig)
    transformer: TransformerConfig = field(default_factory=TransformerConfig)


CFG = AppConfig()

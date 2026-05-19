"""DistilBERT / BERT-base fine-tuning via Hugging Face Transformers."""
from __future__ import annotations
import logging
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification, AutoTokenizer,
        DataCollatorWithPadding, Trainer, TrainingArguments,
    )
    HAS_HF = True
except Exception:                                # pragma: no cover
    HAS_HF = False

from ..config import CFG, MODEL_DIR

log = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
def _compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    tp = ((preds == 1) & (labels == 1)).sum()
    tn = ((preds == 0) & (labels == 0)).sum()
    fp = ((preds == 1) & (labels == 0)).sum()
    fn = ((preds == 0) & (labels == 1)).sum()
    acc = (tp + tn) / max(1, len(labels))
    prec = tp / max(1, tp + fp)
    rec  = tp / max(1, tp + fn)
    f1   = 2 * prec * rec / max(1e-9, prec + rec)
    return {"accuracy": float(acc), "precision": float(prec),
            "recall": float(rec), "f1": float(f1)}


# -----------------------------------------------------------------------------
def train_transformer(train_df: pd.DataFrame, eval_df: pd.DataFrame,
                      *, checkpoint: str | None = None,
                      epochs: int | None = None,
                      output_subdir: str = "distilbert-imdb") -> Path:
    """Fine-tune the chosen transformer checkpoint on the IMDB split."""
    if not HAS_HF:
        raise RuntimeError("Install transformers + torch first.")

    cfg = CFG.transformer
    ckpt = checkpoint or cfg.checkpoint
    epochs = epochs or cfg.epochs

    tok = AutoTokenizer.from_pretrained(ckpt)

    def encode(batch):
        return tok(batch["text"], truncation=True, max_length=cfg.max_len)

    tr = Dataset.from_pandas(train_df.reset_index(drop=True)).map(encode, batched=True)
    ev = Dataset.from_pandas(eval_df.reset_index(drop=True)).map(encode, batched=True)
    keep = ["input_ids", "attention_mask", "label"]
    tr = tr.remove_columns([c for c in tr.column_names if c not in keep])
    ev = ev.remove_columns([c for c in ev.column_names if c not in keep])

    model = AutoModelForSequenceClassification.from_pretrained(ckpt, num_labels=2)

    out_dir = Path(MODEL_DIR) / output_subdir
    args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        learning_rate=cfg.lr,
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_steps=200,
        fp16=cfg.fp16 and torch.cuda.is_available(),
        report_to="none",
    )
    trainer = Trainer(
        model=model, args=args,
        train_dataset=tr, eval_dataset=ev,
        tokenizer=tok, data_collator=DataCollatorWithPadding(tok),
        compute_metrics=_compute_metrics,
    )
    log.info("Fine-tuning %s for %d epoch(s) -> %s", ckpt, epochs, out_dir)
    trainer.train()
    trainer.save_model(str(out_dir))
    tok.save_pretrained(str(out_dir))
    log.info("Final eval: %s", trainer.evaluate())
    return out_dir


# -----------------------------------------------------------------------------
_LOADED = {}


def predict_transformer(text: str, model_dir: str | Path) -> tuple[int, float]:
    """Single-text inference; caches the pipeline in memory."""
    if not HAS_HF:
        raise RuntimeError("Install transformers + torch first.")
    key = str(model_dir)
    if key not in _LOADED:
        from transformers import pipeline
        _LOADED[key] = pipeline("sentiment-analysis", model=key, tokenizer=key)
    pipe = _LOADED[key]
    out = pipe(text[:4_000])[0]
    label_id = 1 if out["label"].upper().endswith(("POS", "1", "POSITIVE")) else 0
    return label_id, float(out["score"])


# -----------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    log.info("Transformer module loaded. HAS_HF=%s", HAS_HF)

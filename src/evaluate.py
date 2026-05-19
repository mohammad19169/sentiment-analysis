"""Evaluation metrics, confusion matrices and ROC curves."""
from __future__ import annotations
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from .config import FIG_DIR, LOG_DIR

log = logging.getLogger(__name__)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


@dataclass
class EvalReport:
    model: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float | None
    n_test: int

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


# -----------------------------------------------------------------------------
def evaluate(name: str, y_true, y_pred,
             y_prob: np.ndarray | None = None) -> EvalReport:
    """Compute aggregate metrics."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rep = EvalReport(
        model=name,
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred)),
        recall=float(recall_score(y_true, y_pred)),
        f1=float(f1_score(y_true, y_pred)),
        roc_auc=float(roc_auc_score(y_true, y_prob)) if y_prob is not None else None,
        n_test=int(len(y_true)),
    )
    log.info("%s -> %s", name, rep.to_json())

    txt_path = Path(LOG_DIR) / f"{name}_report.txt"
    txt_path.write_text(classification_report(y_true, y_pred, digits=4))
    log.info("Wrote %s", txt_path)
    return rep


# -----------------------------------------------------------------------------
def plot_confusion(name: str, y_true, y_pred) -> Path:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred Neg", "Pred Pos"])
    ax.set_yticklabels(["True Neg", "True Pos"])
    ax.set_title(f"Confusion Matrix — {name}")
    for i in range(2):
        for j in range(2):
            c = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color=c, fontsize=12, weight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    path = Path(FIG_DIR) / f"confusion_{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_roc(curves: Dict[str, tuple]) -> Path:
    """curves = {label: (y_true, y_prob)}."""
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    for name, (yt, yp) in curves.items():
        fpr, tpr, _ = roc_curve(yt, yp)
        auc = roc_auc_score(yt, yp)
        ax.plot(fpr, tpr, lw=1.8, label=f"{name}  (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    path = Path(FIG_DIR) / "roc_curves.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


# -----------------------------------------------------------------------------
def summarize(reports: List[EvalReport]) -> pd.DataFrame:
    df = pd.DataFrame([asdict(r) for r in reports])
    df = df.sort_values("f1", ascending=False).reset_index(drop=True)
    out = Path(LOG_DIR) / "summary.csv"
    df.to_csv(out, index=False)
    log.info("Saved evaluation summary -> %s", out)
    return df


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    yt = rng.integers(0, 2, 1000)
    yp = (yt ^ (rng.random(1000) < 0.1).astype(int))
    pr = (yp + rng.normal(0, 0.1, 1000)).clip(0, 1)
    r = evaluate("dummy", yt, yp, pr)
    plot_confusion("dummy", yt, yp)
    print(r.to_json())

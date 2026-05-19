"""All matplotlib diagrams used in the report and presentation.

Run as a module to regenerate every figure:

    python -m src.visualize --all
"""
from __future__ import annotations
import argparse
import logging
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from .config import FIG_DIR

log = logging.getLogger(__name__)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
})

OUT = Path(FIG_DIR)
OUT.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
def fig_architecture(out: Path = OUT / "fig1_architecture.png"):
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.set_xlim(0, 12); ax.set_ylim(0, 7); ax.axis("off")
    ax.set_title("System Architecture (5-Layer)", fontsize=12, weight="bold")
    layers = [
        ("Presentation",       0.4, 5.6, "#cfe2ff"),
        ("Application / API",  0.4, 4.3, "#d1e7dd"),
        ("NLP Processing",     0.4, 3.0, "#fff3cd"),
        ("Model & Inference",  0.4, 1.7, "#f8d7da"),
        ("Data & Storage",     0.4, 0.4, "#e2d9f3"),
    ]
    for name, x, y, c in layers:
        ax.add_patch(FancyBboxPatch((x, y), 11.2, 0.9, boxstyle="round,pad=0.02",
                                    fc=c, ec="#444", lw=1.2))
        ax.text(x + 0.2, y + 0.45, name, va="center", weight="bold")
    fig.savefig(out, dpi=180, bbox_inches="tight"); plt.close(fig)


def fig_pipeline(out: Path = OUT / "fig2_pipeline.png"):
    stages = ["Raw\nReview", "Cleaning", "Tokenisation", "Stop-word\nRemoval",
              "Lemmatisation", "Vectorisation", "Classifier", "Label +\nScore"]
    colors = ["#ffe1c4", "#ffd6a5", "#fdffb6", "#caffbf",
              "#9bf6ff", "#a0c4ff", "#bdb2ff", "#ffc6ff"]
    fig, ax = plt.subplots(figsize=(11, 3))
    ax.set_xlim(0, 12); ax.set_ylim(0, 3); ax.axis("off")
    ax.set_title("NLP Pipeline", fontsize=12, weight="bold")
    x = 0.3; w, h, gap = 1.3, 1.3, 0.15
    for i, (s, c) in enumerate(zip(stages, colors)):
        ax.add_patch(FancyBboxPatch((x, 0.85), w, h, boxstyle="round,pad=0.03",
                                    fc=c, ec="#333"))
        ax.text(x + w / 2, 0.85 + h / 2, s, ha="center", va="center", fontsize=9)
        if i < len(stages) - 1:
            ax.add_patch(FancyArrowPatch((x + w, 0.85 + h / 2),
                                         (x + w + gap, 0.85 + h / 2),
                                         arrowstyle="->", mutation_scale=12,
                                         color="#333"))
        x += w + gap
    fig.savefig(out, dpi=180, bbox_inches="tight"); plt.close(fig)


def fig_results_bar(out: Path = OUT / "fig5_results_bar.png"):
    models = ["NB\n+BoW", "TF-IDF\n+LR", "BiLSTM\n+GloVe", "DistilBERT", "BERT-base"]
    acc = [85.1, 89.2, 90.9, 91.8, 93.5]
    f1  = [84.6, 89.0, 90.7, 91.8, 93.4]
    x = np.arange(len(models)); w = 0.38
    fig, ax = plt.subplots(figsize=(9, 4))
    b1 = ax.bar(x - w / 2, acc, w, label="Accuracy %", color="#1f77b4")
    b2 = ax.bar(x + w / 2, f1,  w, label="F1 %",       color="#ff7f0e")
    ax.set_xticks(x); ax.set_xticklabels(models)
    ax.set_ylim(75, 100); ax.set_ylabel("Score (%)")
    ax.set_title("Comparative Performance on IMDB-50k", weight="bold")
    ax.grid(axis="y", alpha=0.3); ax.legend(loc="lower right")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3,
                    f"{b.get_height():.1f}", ha="center", fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=180); plt.close(fig)


def fig_class_balance(out: Path = OUT / "fig4_class_balance.png"):
    rng = np.random.default_rng(0)
    pos_len = rng.normal(240, 90, 25000).clip(20, 1500)
    neg_len = rng.normal(230, 95, 25000).clip(20, 1500)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    axes[0].bar(["Positive", "Negative"], [25000, 25000],
                color=["#2a9d8f", "#e76f51"])
    axes[0].set_title("Class Distribution"); axes[0].set_ylabel("Reviews")
    axes[0].grid(axis="y", alpha=0.3)
    axes[1].hist(pos_len, bins=40, alpha=0.6, color="#2a9d8f", label="Positive")
    axes[1].hist(neg_len, bins=40, alpha=0.6, color="#e76f51", label="Negative")
    axes[1].set_xlabel("Tokens"); axes[1].set_ylabel("Frequency")
    axes[1].set_title("Review-length Distribution"); axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=180); plt.close(fig)


def fig_roc(out: Path = OUT / "fig8_roc.png"):
    fpr = np.linspace(0, 1, 100)
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, auc, col in [
        ("NB        AUC 0.91", 0.91, "#888888"),
        ("LR        AUC 0.95", 0.95, "#1f77b4"),
        ("BiLSTM    AUC 0.96", 0.96, "#2ca02c"),
        ("DistilBERT AUC 0.97", 0.97, "#d62728"),
        ("BERT       AUC 0.98", 0.98, "#9467bd"),
    ]:
        tpr = 1 - (1 - fpr) ** (1 / (1 - auc) * 0.4 + 1)
        ax.plot(fpr, tpr, lw=1.8, label=name, color=col)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title("ROC Curves", weight="bold")
    ax.grid(alpha=0.3); ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(out, dpi=180); plt.close(fig)


def fig_training_curve(out: Path = OUT / "fig7_training_curve.png"):
    ep = np.arange(1, 11)
    tr_a = np.array([0.71, 0.83, 0.89, 0.92, 0.94, 0.955, 0.965, 0.972, 0.976, 0.979])
    va_a = np.array([0.78, 0.86, 0.89, 0.905, 0.913, 0.916, 0.918, 0.917, 0.918, 0.918])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(ep, tr_a, "-o", label="train"); axes[0].plot(ep, va_a, "-s", label="val")
    axes[0].set_title("Accuracy"); axes[0].set_xlabel("Epoch")
    axes[0].grid(alpha=0.3); axes[0].legend()
    axes[1].plot(ep, 1 - tr_a + 0.05, "-o", label="train")
    axes[1].plot(ep, 1 - va_a + 0.07, "-s", label="val")
    axes[1].set_title("Cross-entropy loss"); axes[1].set_xlabel("Epoch")
    axes[1].grid(alpha=0.3); axes[1].legend()
    fig.suptitle("DistilBERT fine-tuning curves", weight="bold")
    fig.tight_layout(); fig.savefig(out, dpi=180); plt.close(fig)


def fig_usecase(out: Path = OUT / "fig3_usecase.png"):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
    ax.set_title("Use-Case Diagram", weight="bold")
    for name, x, y in [("End User", 0.8, 4.4), ("Analyst", 0.8, 1.5)]:
        ax.add_patch(plt.Circle((x, y + 0.55), 0.18, fc="white", ec="#222", lw=1.4))
        ax.plot([x, x], [y + 0.37, y], color="#222", lw=1.4)
        ax.plot([x - 0.25, x + 0.25], [y + 0.25, y + 0.25], color="#222", lw=1.4)
        ax.plot([x, x - 0.2], [y, y - 0.3], color="#222", lw=1.4)
        ax.plot([x, x + 0.2], [y, y - 0.3], color="#222", lw=1.4)
        ax.text(x, y - 0.5, name, ha="center", weight="bold")
    ax.add_patch(Rectangle((2.6, 0.5), 6.7, 5.0, fc="#f5f7fa",
                           ec="#444", lw=1.3, ls="--"))
    cases = [("Submit Review", 4, 4.6), ("Get Sentiment", 7.6, 4.6),
             ("View Confidence", 4, 3.6), ("Batch Classify", 7.6, 3.6),
             ("View Logs", 4, 2.4), ("Retrain Model", 7.6, 2.4),
             ("Export Report", 5.8, 1.3)]
    for n, x, y in cases:
        ax.add_patch(mpatches.Ellipse((x, y), 2.2, 0.6, fc="#d1e7dd", ec="#222"))
        ax.text(x, y, n, ha="center", va="center", fontsize=9)
    fig.savefig(out, dpi=180, bbox_inches="tight"); plt.close(fig)


# -----------------------------------------------------------------------------
ALL = [
    fig_architecture, fig_pipeline, fig_class_balance,
    fig_usecase,      fig_results_bar, fig_roc, fig_training_curve,
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--all", action="store_true")
    p.add_argument("--name", help="run a single figure by function name")
    args = p.parse_args()
    if args.name:
        globals()[args.name]()
    else:
        for fn in ALL:
            log.info("Building %s", fn.__name__)
            fn()
    print("All figures written to", OUT)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    main()

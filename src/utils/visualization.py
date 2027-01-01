"""Visualization helpers for training history and model evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

# Use a non-interactive backend so plots save cleanly without opening a GUI window.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix


def plot_training_history(history: Any, output_path: str | Path) -> Path:
    """Save training vs. validation accuracy and loss curves to an image file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(history.history["accuracy"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Accuracy subplot
    axes[0].plot(epochs, history.history["accuracy"], marker="o", label="Train Accuracy")
    axes[0].plot(epochs, history.history["val_accuracy"], marker="o", label="Validation Accuracy")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    # Loss subplot
    axes[1].plot(epochs, history.history["loss"], marker="o", label="Train Loss")
    axes[1].plot(epochs, history.history["val_loss"], marker="o", label="Validation Loss")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    fig.suptitle("MNIST CNN Training Performance", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    return output_path


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: str | Path,
    class_labels: list[int] | None = None,
) -> tuple[np.ndarray, Path]:
    """Compute and save a labeled 10x10 confusion matrix heatmap.

    How to read a confusion matrix:
    - Rows = actual (true) digits.
    - Columns = predicted digits.
    - Diagonal squares (top-left to bottom-right) are correct predictions.
    - Off-diagonal numbers show which digits the model confused with each other.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if class_labels is None:
        class_labels = list(range(10))

    cm = confusion_matrix(y_true, y_pred, labels=class_labels)

    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_labels,
        yticklabels=class_labels,
        ax=ax,
    )
    ax.set_title("MNIST Test Confusion Matrix", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Digit")
    ax.set_ylabel("True Digit")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    return cm, output_path

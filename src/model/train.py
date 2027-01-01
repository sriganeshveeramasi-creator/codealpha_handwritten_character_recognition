"""End-to-end training, evaluation, and artifact generation for the MNIST CNN.

Run from the project root:
    python -m src.model.train
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly as `python src/model/train.py` in addition to `python -m src.model.train`.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, "") and str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from sklearn.metrics import classification_report
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from src.data.mnist_loader import load_mnist_data
from src.model.cnn_model import build_cnn_model
from src.utils.visualization import plot_confusion_matrix, plot_training_history

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "digit_cnn.keras"
DEFAULT_CURVES_PATH = PROJECT_ROOT / "docs" / "images" / "training_curves.png"
DEFAULT_CONFUSION_MATRIX_PATH = PROJECT_ROOT / "docs" / "images" / "confusion_matrix.png"


def train_and_evaluate(
    epochs: int = 10,
    batch_size: int = 128,
    validation_split: float = 0.1,
    model_path: Path = DEFAULT_MODEL_PATH,
    curves_path: Path = DEFAULT_CURVES_PATH,
    confusion_matrix_path: Path = DEFAULT_CONFUSION_MATRIX_PATH,
) -> dict[str, float]:
    """Load MNIST, build & train the CNN, evaluate it, and save all outputs."""
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load & preprocess MNIST
    print("\n[1/5] Loading and preprocessing MNIST dataset...")
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_mnist_data(
        validation_split=validation_split
    )
    print(f"      Train:      {x_train.shape}, labels: {y_train.shape}")
    print(f"      Validation: {x_val.shape}, labels: {y_val.shape}")
    print(f"      Test:       {x_test.shape}, labels: {y_test.shape}")

    # 2. Build CNN model
    print("\n[2/5] Building CNN model...")
    model = build_cnn_model(input_shape=x_train.shape[1:], num_classes=10)
    model.summary()

    # 3. Train & validate the model
    # - EarlyStopping stops training if validation loss stops improving for 3 epochs
    #   and restores the best weights seen during training.
    # - ModelCheckpoint continuously saves the best model directly to models/digit_cnn.keras.
    print(f"\n[3/5] Training CNN (up to {epochs} epochs, batch_size={batch_size})...")
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    # Save final best-restored weights explicitly to ensure the target file is up to date.
    model.save(model_path)
    print(f"\n      Saved trained model to: {model_path}")

    # 4. Evaluate on the unseen test set
    print("\n[4/5] Evaluating model on the unseen MNIST test set...")
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"      Test Loss:     {test_loss:.4f}")
    print(f"      Test Accuracy: {test_accuracy:.4f} ({test_accuracy * 100:.2f}%)")

    # 5. Generate accuracy/loss curves & confusion matrix
    print("\n[5/5] Generating evaluation charts and classification report...")
    y_pred_probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    saved_curves = plot_training_history(history, curves_path)
    _, saved_cm = plot_confusion_matrix(y_test, y_pred, confusion_matrix_path)

    print(f"      Saved training curves to:   {saved_curves}")
    print(f"      Saved confusion matrix to:  {saved_cm}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4))

    return {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the MNIST CNN model.")
    parser.add_argument("--epochs", type=int, default=10, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=128, help="Training batch size.")
    parser.add_argument(
        "--validation-split",
        type=float,
        default=0.1,
        help="Fraction of training data reserved for validation.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_evaluate(
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=args.validation_split,
    )

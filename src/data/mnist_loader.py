"""MNIST dataset loading and preprocessing utilities.

Beginner overview:
- MNIST is a standard dataset of 70,000 handwritten digits (0 through 9).
- Every image is grayscale and 28x28 pixels.
- Training set: 60,000 images (we split this into 54,000 train + 6,000 validation).
- Test set: 10,000 unseen images used only at the end to measure real accuracy.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.datasets import mnist


def preprocess_mnist_images(images: np.ndarray) -> np.ndarray:
    """Normalize pixel values to [0.0, 1.0] and add a channel dimension.

    Why?
    - Raw pixel values range from 0 (black) to 255 (white). Dividing by 255.0
      scales them to [0.0, 1.0], which helps the CNN learn faster and more smoothly.
    - Keras Conv2D layers expect 4D input: (num_samples, height, width, channels).
      Grayscale images have 1 channel, so (N, 28, 28) becomes (N, 28, 28, 1).
    """
    images = images.astype("float32") / 255.0
    if images.ndim == 3:
        images = np.expand_dims(images, axis=-1)
    return images


def load_mnist_data(
    validation_split: float = 0.1,
    random_state: int = 42,
) -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    """Load, preprocess, and split the MNIST dataset.

    Returns:
        ((x_train, y_train), (x_val, y_val), (x_test, y_test))
    """
    if not 0.0 < validation_split < 1.0:
        raise ValueError("validation_split must be between 0 and 1.")

    # Step 1: Download/load MNIST from Keras (cached automatically in ~/.keras/datasets)
    (x_train_full, y_train_full), (x_test_raw, y_test) = mnist.load_data()

    # Step 2: Preprocess images (normalize + reshape to 28x28x1)
    x_train_full = preprocess_mnist_images(x_train_full)
    x_test = preprocess_mnist_images(x_test_raw)

    # Step 3: Split training data into train and validation sets.
    # stratify=y_train_full keeps the proportion of digits 0-9 balanced in both splits.
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_full,
        y_train_full,
        test_size=validation_split,
        random_state=random_state,
        stratify=y_train_full,
    )

    return (x_train, y_train), (x_val, y_val), (x_test, y_test)

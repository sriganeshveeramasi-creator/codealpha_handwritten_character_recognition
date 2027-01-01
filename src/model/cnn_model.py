"""Convolutional Neural Network (CNN) architecture for MNIST digit recognition.

Beginner overview of each layer:
- Conv2D: Slides small 3x3 filters over the image to detect visual features
  (edges, curves, loops, corners).
- ReLU activation: Keeps positive signals and zeros out negative ones so the
  network can learn complex patterns.
- MaxPooling2D: Shrinks each feature map by half (2x2), keeping the strongest
  signal while reducing computation and sensitivity to tiny shifts.
- Flatten: Converts 2D feature maps into a 1D vector for the final classifier.
- Dropout: Randomly turns off a fraction of neurons during training to reduce
  overfitting (memorizing training images instead of generalizing).
- Dense(128, relu): Combines detected features to reason about which digit it is.
- Dense(10, softmax): Outputs 10 probabilities (one per digit 0-9) that sum to 1.
"""

from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers


def build_cnn_model(
    input_shape: tuple[int, int, int] = (28, 28, 1),
    num_classes: int = 10,
) -> keras.Model:
    """Create and compile a beginner-friendly CNN for handwritten digits."""
    model = keras.Sequential(
        name="digit_cnn",
        layers=[
            layers.Input(shape=input_shape, name="image_input"),

            # Block 1: Learn simple low-level features (lines, edges)
            layers.Conv2D(32, kernel_size=(3, 3), activation="relu", name="conv1"),
            layers.MaxPooling2D(pool_size=(2, 2), name="pool1"),

            # Block 2: Combine simple features into curves, corners, and loops
            layers.Conv2D(64, kernel_size=(3, 3), activation="relu", name="conv2"),
            layers.MaxPooling2D(pool_size=(2, 2), name="pool2"),

            # Classification head
            layers.Flatten(name="flatten"),
            layers.Dropout(0.3, name="dropout1"),
            layers.Dense(128, activation="relu", name="dense1"),
            layers.Dropout(0.3, name="dropout2"),
            layers.Dense(num_classes, activation="softmax", name="output"),
        ],
    )

    # Compile tells Keras how to train the model:
    # - optimizer="adam": adapts learning step size automatically.
    # - loss="sparse_categorical_crossentropy": ideal when labels are integers (0-9).
    # - metrics=["accuracy"]: reports the percentage of correctly classified digits.
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model

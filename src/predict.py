"""Reusable inference module for predicting handwritten digits (0-9).

Intended usage by the Streamlit frontend:
    from src.predict import predict_digit

    result = predict_digit(uploaded_image)
    digit = result["digit"]            # int, 0-9
    confidence = result["confidence"]  # float, 0.0-1.0
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from tensorflow import keras

from src.utils.image_utils import ImageInput, preprocess_image_for_prediction

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "digit_cnn.keras"

# Cache loaded models in memory so repeated predictions in Streamlit stay fast.
_MODEL_CACHE: dict[Path, keras.Model] = {}


def load_trained_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> keras.Model:
    """Load the saved Keras CNN model (cached after the first load)."""
    resolved_path = Path(model_path).resolve()
    if resolved_path in _MODEL_CACHE:
        return _MODEL_CACHE[resolved_path]

    if not resolved_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{resolved_path}'. "
            "Train it first by running: python -m src.model.train"
        )

    model = keras.models.load_model(resolved_path)
    _MODEL_CACHE[resolved_path] = model
    return model


def predict_digit(
    image: ImageInput,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> dict[str, int | float]:
    """Predict the handwritten digit in an image.

    Args:
        image: A PIL Image, NumPy array, file path, raw bytes, or file-like object.
        model_path: Optional override path to a saved `.keras` model file.

    Returns:
        Dictionary with:
            - "digit": Predicted integer digit (0-9).
            - "confidence": Probability score of the prediction (0.0-1.0).
    """
    model = load_trained_model(model_path)
    processed_image = preprocess_image_for_prediction(image)

    # model.predict returns shape (1, 10): probability for each digit 0 through 9.
    probabilities = model.predict(processed_image, verbose=0)[0]
    predicted_digit = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_digit])

    return {
        "digit": predicted_digit,
        "confidence": confidence,
    }

"""Unit tests for the CNN model, preprocessing, and prediction backend.

Run from the project root (no extra test packages required):
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import io
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from tensorflow import keras
from tensorflow.keras.datasets import mnist

from src.data.mnist_loader import preprocess_mnist_images
from src.model.cnn_model import build_cnn_model
from src.predict import DEFAULT_MODEL_PATH, load_trained_model, predict_digit
from src.utils.image_utils import preprocess_image_for_prediction


class TestCNNModel(unittest.TestCase):
    """Tests for CNN architecture, compilation, and saving/loading."""

    def test_build_cnn_architecture(self) -> None:
        model = build_cnn_model()
        self.assertEqual(model.input_shape, (None, 28, 28, 1))
        self.assertEqual(model.output_shape, (None, 10))
        self.assertEqual(model.count_params(), 225_034)
        self.assertEqual(type(model.optimizer).__name__, "Adam")
        self.assertEqual(model.loss, "sparse_categorical_crossentropy")

    def test_softmax_probabilities_sum_to_one(self) -> None:
        model = build_cnn_model()
        dummy_batch = np.zeros((3, 28, 28, 1), dtype="float32")
        probs = model.predict(dummy_batch, verbose=0)
        self.assertEqual(probs.shape, (3, 10))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(3), atol=1e-5)

    def test_save_and_reload_model_roundtrip(self) -> None:
        model = build_cnn_model()
        sample = np.random.default_rng(0).random((2, 28, 28, 1), dtype="float32")
        preds_before = model.predict(sample, verbose=0)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_file = Path(tmpdir) / "test_digit_cnn.keras"
            model.save(model_file)
            self.assertTrue(model_file.exists())

            reloaded = keras.models.load_model(model_file)
            preds_after = reloaded.predict(sample, verbose=0)

        np.testing.assert_allclose(preds_before, preds_after, atol=1e-6)

    def test_preprocess_mnist_images(self) -> None:
        raw = np.array([[[0, 255], [127, 64]]], dtype=np.uint8)
        processed = preprocess_mnist_images(raw)
        self.assertEqual(processed.shape, (1, 2, 2, 1))
        self.assertEqual(processed.dtype, np.float32)
        self.assertGreaterEqual(float(processed.min()), 0.0)
        self.assertLessEqual(float(processed.max()), 1.0)


class TestImagePreprocessing(unittest.TestCase):
    """Tests for user-image preprocessing utility."""

    def test_output_shape_and_range_for_large_inverted_image(self) -> None:
        # White background with a dark rectangle representing a stroke
        img = Image.new("L", (200, 180), color=255)
        arr = np.array(img)
        arr[40:140, 85:105] = 0
        result = preprocess_image_for_prediction(Image.fromarray(arr))

        self.assertEqual(result.shape, (1, 28, 28, 1))
        self.assertEqual(result.dtype, np.float32)
        self.assertGreaterEqual(float(result.min()), 0.0)
        self.assertLessEqual(float(result.max()), 1.0)
        # Borders should be dark (black background like MNIST)
        self.assertLess(float(result[0, 0, :, 0].mean()), 0.1)

    def test_blank_images_return_zeros(self) -> None:
        blank_white = Image.new("L", (100, 100), color=255)
        blank_black = Image.new("L", (100, 100), color=0)
        blank_rgba = Image.new("RGBA", (100, 100), color=(0, 0, 0, 0))

        for blank in (blank_white, blank_black, blank_rgba):
            out = preprocess_image_for_prediction(blank)
            self.assertEqual(out.shape, (1, 28, 28, 1))
            self.assertEqual(float(out.max()), 0.0)

    def test_invalid_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            preprocess_image_for_prediction(12345)  # type: ignore[arg-type]


class TestPredictDigit(unittest.TestCase):
    """Tests for src.predict.load_trained_model and predict_digit."""

    @classmethod
    def setUpClass(cls) -> None:
        if not DEFAULT_MODEL_PATH.exists():
            raise unittest.SkipTest(
                f"Trained model not found at {DEFAULT_MODEL_PATH}. "
                "Run `python -m src.model.train` first."
            )
        (_, _), (cls.x_test, cls.y_test) = mnist.load_data()
        cls.sample_indices = [int(np.where(cls.y_test == d)[0][0]) for d in range(10)]

    def _assert_valid_prediction_dict(self, result: object) -> None:
        self.assertIsInstance(result, dict)
        assert isinstance(result, dict)
        self.assertEqual(set(result.keys()), {"digit", "confidence"})
        self.assertIs(type(result["digit"]), int)
        self.assertGreaterEqual(result["digit"], 0)
        self.assertLessEqual(result["digit"], 9)
        self.assertIs(type(result["confidence"]), float)
        self.assertTrue(math.isfinite(result["confidence"]))
        self.assertGreaterEqual(result["confidence"], 0.0)
        self.assertLessEqual(result["confidence"], 1.0)

    def test_trained_model_is_cached(self) -> None:
        first = load_trained_model()
        second = load_trained_model()
        self.assertIs(first, second)

    def test_missing_model_raises_file_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_path = Path(tmpdir) / "missing_model.keras"
            with self.assertRaises(FileNotFoundError) as ctx:
                load_trained_model(missing_path)
            self.assertIn("python -m src.model.train", str(ctx.exception))

    def test_predict_mnist_digits_zero_through_nine(self) -> None:
        for expected_digit, idx in zip(range(10), self.sample_indices):
            image = self.x_test[idx].astype("float32") / 255.0
            result = predict_digit(image)
            self._assert_valid_prediction_dict(result)
            self.assertEqual(result["digit"], expected_digit)

    def test_predict_digit_supports_multiple_input_formats(self) -> None:
        idx7 = self.sample_indices[7]
        arr7_u8 = self.x_test[idx7]
        pil7_wob = Image.fromarray(arr7_u8)
        pil7_bow_big = ImageOps.invert(pil7_wob.resize((220, 220)))
        pil7_rgb = pil7_bow_big.convert("RGB")

        # Transparent RGBA canvas with black ink (common in drawing widgets)
        rgba_blk = np.zeros((200, 200, 4), dtype=np.uint8)
        mask = np.array(pil7_wob.resize((130, 130)))
        rgba_blk[35:165, 35:165, :3] = 0
        rgba_blk[35:165, 35:165, 3] = mask
        pil7_rgba_blk = Image.fromarray(rgba_blk, mode="RGBA")

        buf = io.BytesIO()
        pil7_bow_big.save(buf, format="PNG")
        png_bytes = buf.getvalue()
        buf.seek(0)

        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "digit7.png"
            pil7_bow_big.save(img_path)

            inputs = [
                ("numpy uint8", arr7_u8),
                ("numpy inverted float", 1.0 - (arr7_u8.astype("float32") / 255.0)),
                ("PIL white-on-black", pil7_wob),
                ("PIL black-on-white", pil7_bow_big),
                ("PIL RGB", pil7_rgb),
                ("PIL RGBA black ink", pil7_rgba_blk),
                ("PNG bytes", png_bytes),
                ("BytesIO stream", buf),
                ("str path", str(img_path)),
                ("Path object", img_path),
            ]
            for label, inp in inputs:
                with self.subTest(input_format=label):
                    result = predict_digit(inp)
                    self._assert_valid_prediction_dict(result)
                    self.assertEqual(result["digit"], 7)

    def test_predict_digit_invalid_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            predict_digit(12345)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

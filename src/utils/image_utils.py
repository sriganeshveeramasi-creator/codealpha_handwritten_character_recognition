"""Reusable image preprocessing helpers for handwritten digit inference.

Why is this needed?
- MNIST digits are white strokes centered inside a 28x28 black square.
- Real user inputs (uploaded photos, MS Paint drawings, Streamlit canvas images)
  come in many sizes, color formats (RGB/RGBA), and often have black ink on a
  white or transparent background.
- This module converts any common image input into the exact (1, 28, 28, 1)
  float32 format the trained CNN expects.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageOps


ImageInput = Image.Image | np.ndarray | str | Path | bytes | BinaryIO


def _to_pil_image(image: ImageInput) -> Image.Image:
    """Convert supported input types into a PIL Image."""
    if isinstance(image, Image.Image):
        return image.copy()

    if isinstance(image, (str, Path)):
        return Image.open(image)

    if isinstance(image, (bytes, bytearray)):
        return Image.open(io.BytesIO(image))

    if hasattr(image, "read"):
        raw = image.read()
        if hasattr(image, "seek"):
            image.seek(0)
        return Image.open(io.BytesIO(raw))

    if isinstance(image, np.ndarray):
        arr = np.squeeze(image)
        if arr.ndim not in (2, 3):
            raise ValueError(
                f"Expected a 2D grayscale or 3D color NumPy image, got shape {image.shape}."
            )
        if np.issubdtype(arr.dtype, np.floating):
            arr = arr * 255.0 if arr.max() <= 1.0 else arr
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    raise TypeError(
        "Unsupported image type. Provide a PIL.Image, numpy.ndarray, file path, "
        "bytes, or file-like object."
    )


def _flatten_alpha_to_grayscale(img: Image.Image) -> Image.Image:
    """Handle transparent RGBA/LA images safely before converting to grayscale."""
    if img.mode in ("RGBA", "LA"):
        rgba = img.convert("RGBA")
        arr = np.array(rgba, dtype=np.uint8)
        alpha = arr[:, :, 3]
        visible = alpha > 20
        if not np.any(visible):
            return Image.new("L", rgba.size, color=0)

        # If strokes are light-colored, composite on black; if dark, composite on white.
        mean_rgb = arr[:, :, :3][visible].mean()
        bg_color = (0, 0, 0, 255) if mean_rgb > 127 else (255, 255, 255, 255)
        background = Image.new("RGBA", rgba.size, color=bg_color)
        composited = Image.alpha_composite(background, rgba)
        return composited.convert("L")

    return img.convert("L")


def preprocess_image_for_prediction(image: ImageInput) -> np.ndarray:
    """Convert an input digit image into shape (1, 28, 28, 1) float32 in [0, 1]."""
    # Fast path: if already a 28x28 floating-point array (e.g., an MNIST sample).
    if isinstance(image, np.ndarray):
        squeezed = np.squeeze(image)
        if squeezed.shape == (28, 28) and np.issubdtype(squeezed.dtype, np.floating):
            arr_f = squeezed.astype("float32")
            if arr_f.max() > 1.0:
                normalized = np.clip(arr_f / 255.0, 0.0, 1.0)
            else:
                normalized = np.clip(arr_f, 0.0, 1.0)
            border = np.concatenate(
                [normalized[0, :], normalized[-1, :], normalized[:, 0], normalized[:, -1]]
            )
            if border.mean() > 0.5:
                normalized = 1.0 - normalized
            return normalized.reshape(1, 28, 28, 1)

    pil_img = _to_pil_image(image)
    gray = _flatten_alpha_to_grayscale(pil_img)
    arr = np.array(gray, dtype=np.uint8)

    # Check border brightness: MNIST digits are white on black, so invert light backgrounds.
    border_pixels = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    if border_pixels.mean() > 127:
        gray = ImageOps.invert(gray)
        arr = np.array(gray, dtype=np.uint8)

    # Crop tightly around the drawn digit (ignoring faint background noise).
    threshold = 20
    ys, xs = np.where(arr > threshold)
    if len(xs) == 0 or len(ys) == 0:
        # Blank image: return an all-black tensor so callers receive a valid shape.
        return np.zeros((1, 28, 28, 1), dtype="float32")

    x_min, x_max = int(xs.min()), int(xs.max()) + 1
    y_min, y_max = int(ys.min()), int(ys.max()) + 1
    cropped = gray.crop((x_min, y_min, x_max, y_max))

    # Resize while keeping aspect ratio so the longest side is 20 px (MNIST standard).
    crop_w, crop_h = cropped.size
    if crop_w > crop_h:
        new_w = 20
        new_h = max(1, int(round(crop_h * (20 / crop_w))))
    else:
        new_h = 20
        new_w = max(1, int(round(crop_w * (20 / crop_h))))

    resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # Center the digit on a 28x28 black canvas.
    canvas = Image.new("L", (28, 28), color=0)
    offset_x = (28 - new_w) // 2
    offset_y = (28 - new_h) // 2
    canvas.paste(resized, (offset_x, offset_y))

    normalized = np.array(canvas, dtype="float32") / 255.0
    return normalized.reshape(1, 28, 28, 1)

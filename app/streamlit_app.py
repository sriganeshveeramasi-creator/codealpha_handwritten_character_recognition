"""Streamlit frontend for the Handwritten Character Recognition project.

This file handles ONLY the user interface:
- Landing section explaining the project
- Interactive drawing canvas and image upload input
- Predict and Clear / Reset controls
- Result panel showing predicted digit and confidence (or a clear status
  message when the backend ML model is not connected)

Backend Integration Contract
----------------------------
When the CNN model branch is merged, this app will import:
    from src.predict import predict

Expected function signature:
    predict(image: PIL.Image.Image) -> tuple[int | str, float]
        - Input:  PIL.Image.Image (RGB image from the canvas or file upload)
        - Output: (predicted_digit, confidence)
                  where confidence is a float between 0.0 and 1.0
                  (percentages from 0 to 100 are also handled cleanly)
"""

from __future__ import annotations

import html
import sys
import textwrap
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image
import streamlit as st

# ---------------------------------------------------------------------------
# 1. Project Path Setup
# ---------------------------------------------------------------------------
# Add the repository root to sys.path so `from src.predict import predict`
# works even when Streamlit is run from inside the `app/` folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# 2. Safe Optional Import for Drawing Canvas
# ---------------------------------------------------------------------------
def load_canvas_component() -> Callable[..., Any] | None:
    """Import `st_canvas` safely with compatibility for newer Streamlit versions."""
    try:
        # Older `streamlit-drawable-canvas` versions look for
        # `streamlit.elements.image.image_to_url`, which moved in Streamlit 1.40+.
        from streamlit.elements import image as st_image

        if not hasattr(st_image, "image_to_url"):
            try:
                from streamlit.elements.lib import image_utils

                if hasattr(image_utils, "image_to_url"):
                    st_image.image_to_url = image_utils.image_to_url
            except Exception:
                pass
    except Exception:
        pass

    try:
        from streamlit_drawable_canvas import st_canvas

        return st_canvas
    except ImportError:
        return None


ST_CANVAS = load_canvas_component()


# ---------------------------------------------------------------------------
# 3. Safe Backend Model Import (NO Fake Predictions)
# ---------------------------------------------------------------------------
PredictFn = Callable[[Image.Image], tuple[Any, float]]


def load_predict_function() -> tuple[PredictFn | None, str]:
    """Try to load `predict` from `src/predict.py`.

    Returns:
        (predict_function, status_message)
        If the module or function is not ready yet, returns (None, reason).
    """
    try:
        from src import predict as predict_module
    except (ImportError, ModuleNotFoundError) as exc:
        return None, f"Backend module `src/predict.py` is not available yet ({exc})."
    except Exception as exc:
        return None, f"Could not load `src/predict.py`: {exc}"

    predict_fn = getattr(predict_module, "predict", None)
    if not callable(predict_fn):
        return (
            None,
            "Found `src/predict.py`, but it does not define a callable `predict(image)` function yet.",
        )

    return predict_fn, "Connected to `src/predict.py`."


# ---------------------------------------------------------------------------
# 4. Page Configuration & Custom Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Handwritten Character Recognition",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def render_html(markup: str) -> None:
    """Render HTML cleanly without Streamlit treating indented lines as code blocks."""
    cleaned = "\n".join(line.lstrip() for line in markup.splitlines()).strip()
    st.markdown(cleaned, unsafe_allow_html=True)


def inject_custom_styles() -> None:
    """Apply clean, modern, theme-friendly CSS styling with mobile responsiveness."""
    render_html(
        """
        <style>
            /* Container spacing */
            .block-container {
                max-width: 1120px;
                padding-top: 2rem;
                padding-bottom: 3rem;
            }

            /* Top brand bar */
            .hcr-topbar {
                display: flex;
                align-items: center;
                justify-content: space-between;
                flex-wrap: wrap;
                gap: 0.75rem;
                margin-bottom: 1.5rem;
                padding-bottom: 1rem;
                border-bottom: 1px solid rgba(148, 163, 184, 0.25);
            }

            .hcr-brand {
                display: flex;
                align-items: center;
                gap: 0.6rem;
                font-weight: 700;
                font-size: 0.98rem;
                letter-spacing: -0.01em;
                color: var(--text-color);
            }

            .hcr-brand-dot {
                width: 10px;
                height: 10px;
                border-radius: 999px;
                background: linear-gradient(135deg, #4f46e5, #2563eb);
                display: inline-block;
            }

            .hcr-status-pill {
                display: inline-flex;
                align-items: center;
                gap: 0.45rem;
                font-size: 0.82rem;
                font-weight: 600;
                padding: 0.35rem 0.85rem;
                border-radius: 999px;
                border: 1px solid rgba(148, 163, 184, 0.3);
            }

            .hcr-status-pill.connected {
                background: rgba(16, 185, 129, 0.12);
                border-color: rgba(16, 185, 129, 0.35);
                color: #059669;
            }

            .hcr-status-pill.disconnected {
                background: rgba(245, 158, 11, 0.12);
                border-color: rgba(245, 158, 11, 0.35);
                color: #b45309;
            }

            /* Hero / landing section */
            .hcr-hero {
                padding: 2rem 2.25rem;
                border-radius: 20px;
                border: 1px solid rgba(148, 163, 184, 0.25);
                background:
                    radial-gradient(circle at top right, rgba(79, 70, 229, 0.12), transparent 55%),
                    radial-gradient(circle at bottom left, rgba(37, 99, 235, 0.08), transparent 50%),
                    var(--secondary-background-color);
                margin-bottom: 1.75rem;
            }

            .hcr-eyebrow {
                display: inline-block;
                font-size: 0.78rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                color: #4f46e5;
                background: rgba(79, 70, 229, 0.1);
                padding: 0.28rem 0.7rem;
                border-radius: 999px;
                margin-bottom: 0.9rem;
            }

            .hcr-hero h1 {
                font-size: clamp(1.9rem, 3.6vw, 2.75rem);
                line-height: 1.15;
                font-weight: 800;
                letter-spacing: -0.025em;
                margin: 0 0 0.75rem 0;
                color: var(--text-color);
            }

            .hcr-hero p {
                font-size: 1.04rem;
                line-height: 1.65;
                max-width: 68ch;
                margin: 0;
                opacity: 0.85;
                color: var(--text-color);
            }

            /* Highlight cards inside landing area */
            .hcr-feature-card {
                padding: 1rem 1.15rem;
                border-radius: 14px;
                border: 1px solid rgba(148, 163, 184, 0.22);
                background: var(--secondary-background-color);
                height: 100%;
                margin-bottom: 0.75rem;
            }

            .hcr-feature-title {
                font-size: 0.94rem;
                font-weight: 700;
                margin-bottom: 0.25rem;
                color: var(--text-color);
            }

            .hcr-feature-desc {
                font-size: 0.86rem;
                line-height: 1.5;
                opacity: 0.78;
                color: var(--text-color);
            }

            /* Section headers inside workspace cards */
            .hcr-card-header {
                display: flex;
                align-items: center;
                justify-content: space-between;
                margin-bottom: 0.75rem;
            }

            .hcr-card-title {
                font-size: 1.15rem;
                font-weight: 700;
                margin: 0;
                color: var(--text-color);
            }

            .hcr-card-subtitle {
                font-size: 0.88rem;
                opacity: 0.75;
                margin: 0.15rem 0 0.9rem 0;
                color: var(--text-color);
            }

            /* Segmented look for the input mode radio */
            div[data-testid="stRadio"] div[role="radiogroup"] {
                flex-direction: row;
                gap: 0.5rem;
                background: rgba(148, 163, 184, 0.12);
                padding: 0.3rem;
                border-radius: 12px;
                border: 1px solid rgba(148, 163, 184, 0.2);
                width: fit-content;
                margin-bottom: 0.75rem;
            }

            div[data-testid="stRadio"] div[role="radiogroup"] label {
                margin: 0 !important;
                padding: 0.38rem 0.95rem;
                border-radius: 9px;
                cursor: pointer;
                transition: background 0.15s ease;
            }

            div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
                background: rgba(79, 70, 229, 0.14);
                font-weight: 600;
            }

            /* Primary & secondary buttons */
            .stButton > button {
                border-radius: 11px;
                padding: 0.6rem 1.25rem;
                font-weight: 600;
                transition: transform 0.12s ease, box-shadow 0.12s ease;
            }

            .stButton > button[kind="primary"] {
                background: linear-gradient(135deg, #4f46e5, #2563eb);
                border: none;
                color: #ffffff;
                box-shadow: 0 6px 16px rgba(79, 70, 229, 0.25);
            }

            .stButton > button[kind="primary"]:hover {
                transform: translateY(-1px);
                box-shadow: 0 8px 20px rgba(79, 70, 229, 0.32);
            }

            /* Result states */
            .hcr-result-box {
                padding: 1.75rem 1.5rem;
                border-radius: 16px;
                border: 1px dashed rgba(148, 163, 184, 0.42);
                text-align: center;
                background: rgba(148, 163, 184, 0.05);
            }

            .hcr-result-box.warning {
                border-style: solid;
                border-color: rgba(245, 158, 11, 0.45);
                background: rgba(245, 158, 11, 0.08);
                text-align: left;
            }

            .hcr-result-box.error {
                border-style: solid;
                border-color: rgba(239, 68, 68, 0.45);
                background: rgba(239, 68, 68, 0.08);
                text-align: left;
            }

            .hcr-result-box.success {
                border-style: solid;
                border-color: rgba(79, 70, 229, 0.35);
                background:
                    radial-gradient(circle at top, rgba(79, 70, 229, 0.12), transparent 65%),
                    var(--secondary-background-color);
            }

            .hcr-digit-badge {
                display: inline-flex;
                align-items: center;
                justify-content: center;
                width: 112px;
                height: 112px;
                margin: 0.75rem auto 1rem auto;
                border-radius: 24px;
                background: linear-gradient(135deg, #4f46e5, #2563eb);
                color: #ffffff;
                font-size: 4rem;
                font-weight: 800;
                line-height: 1;
                box-shadow: 0 14px 28px rgba(79, 70, 229, 0.28);
            }

            .hcr-confidence-label {
                font-size: 0.85rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                opacity: 0.7;
                margin-bottom: 0.2rem;
            }

            .hcr-confidence-value {
                font-size: 1.7rem;
                font-weight: 800;
                color: var(--text-color);
                margin-bottom: 0.65rem;
            }

            .hcr-progress-track {
                width: 100%;
                height: 10px;
                border-radius: 999px;
                background: rgba(148, 163, 184, 0.24);
                overflow: hidden;
                margin-bottom: 0.5rem;
            }

            .hcr-progress-fill {
                height: 100%;
                border-radius: 999px;
                background: linear-gradient(90deg, #4f46e5, #2563eb);
            }

            /* Steps strip */
            .hcr-step-card {
                padding: 1rem 1.15rem;
                border-radius: 14px;
                border: 1px solid rgba(148, 163, 184, 0.22);
                background: var(--secondary-background-color);
                height: 100%;
            }

            .hcr-step-num {
                display: inline-flex;
                align-items: center;
                justify-content: center;
                width: 26px;
                height: 26px;
                border-radius: 8px;
                background: rgba(79, 70, 229, 0.14);
                color: #4f46e5;
                font-weight: 800;
                font-size: 0.82rem;
                margin-bottom: 0.5rem;
            }

            /* Footer */
            .hcr-footer {
                margin-top: 2.5rem;
                padding-top: 1.25rem;
                border-top: 1px solid rgba(148, 163, 184, 0.25);
                text-align: center;
                font-size: 0.85rem;
                opacity: 0.72;
                color: var(--text-color);
            }

            /* Mobile responsiveness */
            @media (max-width: 768px) {
                .block-container {
                    padding-top: 1rem;
                    padding-left: 1rem;
                    padding-right: 1rem;
                }

                .hcr-hero {
                    padding: 1.4rem 1.25rem;
                    border-radius: 16px;
                }

                .hcr-digit-badge {
                    width: 92px;
                    height: 92px;
                    font-size: 3.25rem;
                }

                div[data-testid="stRadio"] div[role="radiogroup"] {
                    width: 100%;
                    justify-content: space-between;
                }

                div[data-testid="stRadio"] div[role="radiogroup"] label {
                    flex: 1;
                    text-align: center;
                    padding: 0.4rem 0.5rem;
                }
            }
        </style>
        """
    )


# ---------------------------------------------------------------------------
# 5. Session State Initialization
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    """Create default session state values used for reset and result display."""
    if "canvas_key" not in st.session_state:
        st.session_state.canvas_key = 0
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0
    if "result_state" not in st.session_state:
        st.session_state.result_state = None


def reset_workspace() -> None:
    """Clear the drawing canvas, uploaded image, and displayed result."""
    st.session_state.canvas_key += 1
    st.session_state.uploader_key += 1
    st.session_state.result_state = None


# ---------------------------------------------------------------------------
# 6. Image Helper Functions
# ---------------------------------------------------------------------------
def canvas_has_drawing(image_data: np.ndarray | None) -> bool:
    """Check whether the user has drawn any stroke on the dark canvas."""
    if image_data is None or image_data.size == 0:
        return False
    # Check only RGB channels for bright strokes drawn on the #000000 background.
    rgb = image_data[:, :, :3]
    return bool(np.any(rgb > 15))


def canvas_array_to_pil(image_data: np.ndarray) -> Image.Image:
    """Convert the RGBA NumPy array returned by `st_canvas` into an RGB PIL image."""
    rgba_image = Image.fromarray(image_data.astype("uint8"), mode="RGBA")
    background = Image.new("RGBA", rgba_image.size, (0, 0, 0, 255))
    composited = Image.alpha_composite(background, rgba_image)
    return composited.convert("RGB")


def uploaded_file_to_pil(uploaded_file: Any) -> Image.Image:
    """Read an uploaded image file safely and convert it to RGB."""
    image = Image.open(uploaded_file)
    if image.mode in ("RGBA", "LA", "P"):
        rgba_image = image.convert("RGBA")
        # Composite transparent images onto white so dark ink strokes stay visible.
        background = Image.new("RGBA", rgba_image.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba_image).convert("RGB")
    return image.convert("RGB")


def normalize_confidence(raw_confidence: Any) -> float:
    """Convert confidence from either 0.0–1.0 or 0–100 scale to a 0–100 percentage."""
    value = float(raw_confidence)
    if 0.0 <= value <= 1.0:
        value *= 100.0
    return max(0.0, min(100.0, value))


# ---------------------------------------------------------------------------
# 7. UI Sections
# ---------------------------------------------------------------------------
def render_header(is_model_connected: bool) -> None:
    """Render the top status bar and landing hero section."""
    status_class = "connected" if is_model_connected else "disconnected"
    status_label = "● Model Connected" if is_model_connected else "● Model Not Connected"

    render_html(
        f"""
        <div class="hcr-topbar">
            <div class="hcr-brand">
                <span class="hcr-brand-dot"></span>
                <span>CodeAlpha ML Project</span>
            </div>
            <div class="hcr-status-pill {status_class}">{status_label}</div>
        </div>
        <section class="hcr-hero">
            <span class="hcr-eyebrow">Digit Recognition Interface</span>
            <h1>Handwritten Character Recognition</h1>
            <p>
                An interactive web interface for recognizing handwritten digits (<strong>0–9</strong>)
                using a Convolutional Neural Network (CNN) trained on the MNIST dataset.
                Draw a digit directly on the canvas or upload an image file, then click
                <strong>Predict</strong> to inspect the model's prediction and confidence score.
            </p>
        </section>
        """
    )

    col1, col2, col3 = st.columns(3, gap="medium")
    with col1:
        render_html(
            """
            <div class="hcr-feature-card">
                <div class="hcr-feature-title">Draw on Canvas</div>
                <div class="hcr-feature-desc">
                    Sketch any digit from 0 to 9 with adjustable stroke thickness on an MNIST-style dark pad.
                </div>
            </div>
            """
        )
    with col2:
        render_html(
            """
            <div class="hcr-feature-card">
                <div class="hcr-feature-title">Upload an Image</div>
                <div class="hcr-feature-desc">
                    Test your own handwritten digit photos or saved PNG, JPG, JPEG, and WEBP images.
                </div>
            </div>
            """
        )
    with col3:
        render_html(
            """
            <div class="hcr-feature-card">
                <div class="hcr-feature-title">Ready for CNN Backend</div>
                <div class="hcr-feature-desc">
                    Built to plug straight into <code>src/predict.py</code> with zero fake or placeholder predictions.
                </div>
            </div>
            """
        )


def render_drawing_input() -> Image.Image | None:
    """Render the interactive drawing canvas and return a PIL image if drawn."""
    if ST_CANVAS is None:
        st.warning(
            "The drawing canvas package is not installed yet. "
            "Install it with: `pip install streamlit-drawable-canvas-fix`"
        )
        return None

    stroke_width = st.slider(
        "Brush thickness",
        min_value=8,
        max_value=32,
        value=18,
        step=2,
        help="Thicker strokes usually look closer to MNIST handwritten digits.",
    )

    st.caption("Draw a single digit (0–9) centered inside the black square.")

    # Use a centered white-on-black canvas to match MNIST polarity.
    canvas_result = ST_CANVAS(
        fill_color="rgba(255, 255, 255, 0.0)",
        stroke_width=stroke_width,
        stroke_color="#FFFFFF",
        background_color="#000000",
        update_streamlit=True,
        height=280,
        width=280,
        drawing_mode="freedraw",
        key=f"digit_canvas_{st.session_state.canvas_key}",
    )

    if canvas_result.image_data is not None and canvas_has_drawing(canvas_result.image_data):
        return canvas_array_to_pil(canvas_result.image_data)
    return None


def render_upload_input() -> Image.Image | None:
    """Render the image upload widget with preview and return a PIL image if provided."""
    uploaded_file = st.file_uploader(
        "Choose a handwritten digit image",
        type=["png", "jpg", "jpeg", "webp"],
        key=f"digit_uploader_{st.session_state.uploader_key}",
        help="Upload a clear image containing a single handwritten digit (0–9).",
    )

    if uploaded_file is None:
        return None

    try:
        image = uploaded_file_to_pil(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read the uploaded image: {exc}")
        return None

    st.image(image, caption=f"Uploaded preview ({image.width} × {image.height} px)", width=240)
    return image


def render_result_panel(predict_fn: PredictFn | None, status_reason: str) -> None:
    """Render the prediction result area based on the current state."""
    render_html(
        """
        <div class="hcr-card-header">
            <h2 class="hcr-card-title">Prediction Result</h2>
        </div>
        <p class="hcr-card-subtitle">
            View the predicted digit and confidence score returned by the CNN model.
        </p>
        """
    )

    result = st.session_state.result_state

    # Case 1: User hasn't clicked Predict yet.
    if result is None:
        note = (
            "Model backend is connected and ready for predictions."
            if predict_fn is not None
            else "Model is not connected yet — clicking Predict will show the connection status."
        )
        render_html(
            f"""
            <div class="hcr-result-box">
                <div style="font-size: 2.3rem; margin-bottom: 0.4rem;">🔍</div>
                <div style="font-size: 1.05rem; font-weight: 700; margin-bottom: 0.35rem;">
                    Waiting for Input
                </div>
                <p style="font-size: 0.92rem; opacity: 0.78; margin: 0;">
                    Draw a digit or upload an image on the left, then click <strong>Predict</strong>.
                </p>
                <p style="font-size: 0.82rem; opacity: 0.65; margin: 0.75rem 0 0 0;">
                    {note}
                </p>
            </div>
            """
        )
        return

    status = result["status"]

    # Case 2: Predict was clicked with no drawing or uploaded file.
    if status == "no_input":
        render_html(
            """
            <div class="hcr-result-box warning">
                <div style="font-size: 1.02rem; font-weight: 700; margin-bottom: 0.35rem;">
                    No Image Provided
                </div>
                <p style="font-size: 0.92rem; margin: 0; opacity: 0.88;">
                    Please draw a handwritten digit on the canvas or upload an image file
                    before clicking <strong>Predict</strong>.
                </p>
            </div>
            """
        )
        return

    # Case 3: Backend model (`src/predict.py`) is not connected yet.
    if status == "model_not_connected":
        render_html(
            """
            <div class="hcr-result-box warning">
                <div style="font-size: 1.05rem; font-weight: 700; margin-bottom: 0.4rem;">
                    ⚠️ Model Not Connected
                </div>
                <p style="font-size: 0.93rem; line-height: 1.55; margin: 0;">
                    The CNN prediction backend is not connected yet, so no prediction can be made.
                    This interface intentionally does <strong>not</strong> display fake or placeholder predictions.
                </p>
            </div>
            """
        )
        if result.get("image") is not None:
            st.write("")
            st.image(result["image"], caption="Input image captured and ready for the model", width=160)

        with st.expander("Backend Integration Details"):
            st.markdown(
                textwrap.dedent(
                    f"""\
                    - **Status:** {status_reason}
                    - **Expected file:** `src/predict.py`
                    - **Expected function:** `predict(image)` accepting a `PIL.Image.Image`
                    - **Expected return value:** `(predicted_digit, confidence)`
                    """
                )
            )
        return

    # Case 4: Backend raised an error while running prediction.
    if status == "error":
        safe_message = html.escape(str(result["message"]))
        render_html(
            f"""
            <div class="hcr-result-box error">
                <div style="font-size: 1.02rem; font-weight: 700; margin-bottom: 0.35rem;">
                    Prediction Failed
                </div>
                <p style="font-size: 0.9rem; margin: 0; opacity: 0.9;">
                    {safe_message}
                </p>
            </div>
            """
        )
        return

    # Case 5: Real prediction received from `src/predict.py`.
    digit = html.escape(str(result["digit"]))
    confidence = result["confidence"]

    render_html(
        f"""
        <div class="hcr-result-box success">
            <div class="hcr-confidence-label">Predicted Digit</div>
            <div class="hcr-digit-badge">{digit}</div>
            <div class="hcr-confidence-label">Confidence</div>
            <div class="hcr-confidence-value">{confidence:.2f}%</div>
            <div class="hcr-progress-track">
                <div class="hcr-progress-fill" style="width: {confidence:.2f}%;"></div>
            </div>
        </div>
        """
    )

    if result.get("image") is not None:
        st.write("")
        st.image(result["image"], caption="Analyzed input image", width=140)


def render_how_it_works() -> None:
    """Render a compact 3-step guide at the bottom of the workspace."""
    st.markdown("### How It Works")
    s1, s2, s3 = st.columns(3, gap="medium")
    with s1:
        render_html(
            """
            <div class="hcr-step-card">
                <div class="hcr-step-num">1</div>
                <div class="hcr-feature-title">Provide a Digit</div>
                <div class="hcr-feature-desc">
                    Draw a single digit (0–9) in the canvas or upload a clear image file from your device.
                </div>
            </div>
            """
        )
    with s2:
        render_html(
            """
            <div class="hcr-step-card">
                <div class="hcr-step-num">2</div>
                <div class="hcr-feature-title">Run Prediction</div>
                <div class="hcr-feature-desc">
                    Click <strong>Predict</strong> to send the image directly to <code>src/predict.py</code>.
                </div>
            </div>
            """
        )
    with s3:
        render_html(
            """
            <div class="hcr-step-card">
                <div class="hcr-step-num">3</div>
                <div class="hcr-feature-title">Review Result</div>
                <div class="hcr-feature-desc">
                    See the recognized digit and model confidence score, then click <strong>Clear / Reset</strong> to try again.
                </div>
            </div>
            """
        )


def render_footer() -> None:
    """Render a clean minimal footer."""
    render_html(
        """
        <div class="hcr-footer">
            CodeAlpha Handwritten Character Recognition &bull; Frontend UI built with Streamlit
            &bull; Branch: <code>feature/website-ui</code>
        </div>
        """
    )


# ---------------------------------------------------------------------------
# 8. Main Application Flow
# ---------------------------------------------------------------------------
def main() -> None:
    """Build and run the Streamlit user interface."""
    inject_custom_styles()
    init_session_state()

    # Check if the teammate's prediction backend is available.
    predict_fn, status_reason = load_predict_function()

    render_header(is_model_connected=predict_fn is not None)

    st.write("")

    # Responsive two-column workspace (automatically stacks on narrow screens).
    input_col, result_col = st.columns([1.15, 1], gap="large")

    with input_col:
        with st.container(border=True):
            render_html(
                """
                <div class="hcr-card-header">
                    <h2 class="hcr-card-title">Input Digit</h2>
                </div>
                <p class="hcr-card-subtitle">
                    Choose whether to draw directly on the canvas or upload an image file.
                </p>
                """
            )

            input_mode = st.radio(
                "Input method",
                options=["Draw a Digit", "Upload an Image"],
                horizontal=True,
                label_visibility="collapsed",
            )

            if input_mode == "Draw a Digit":
                selected_image = render_drawing_input()
            else:
                selected_image = render_upload_input()

            st.write("")

            # Action buttons
            btn_predict_col, btn_clear_col = st.columns(2, gap="small")
            with btn_predict_col:
                predict_clicked = st.button(
                    "Predict",
                    type="primary",
                    use_container_width=True,
                )
            with btn_clear_col:
                clear_clicked = st.button(
                    "Clear / Reset",
                    use_container_width=True,
                )

            if clear_clicked:
                reset_workspace()
                st.rerun()

            if predict_clicked:
                if selected_image is None:
                    st.session_state.result_state = {"status": "no_input"}
                elif predict_fn is None:
                    st.session_state.result_state = {
                        "status": "model_not_connected",
                        "image": selected_image,
                    }
                else:
                    try:
                        with st.spinner("Analyzing handwritten digit..."):
                            prediction = predict_fn(selected_image)
                        if not isinstance(prediction, (tuple, list)) or len(prediction) != 2:
                            raise ValueError(
                                "Expected predict(image) to return a (predicted_digit, confidence) tuple."
                            )
                        predicted_digit, raw_confidence = prediction
                        st.session_state.result_state = {
                            "status": "predicted",
                            "digit": predicted_digit,
                            "confidence": normalize_confidence(raw_confidence),
                            "image": selected_image,
                        }
                    except Exception as exc:
                        st.session_state.result_state = {
                            "status": "error",
                            "message": f"An error occurred while running src/predict.py: {exc}",
                        }

    with result_col:
        with st.container(border=True):
            render_result_panel(predict_fn, status_reason)

    st.write("")
    render_how_it_works()
    render_footer()


if __name__ == "__main__":
    main()

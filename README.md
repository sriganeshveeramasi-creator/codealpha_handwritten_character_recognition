# Handwritten Character Recognition (CNN + MNIST)

A beginner-friendly Machine Learning internship project (CodeAlpha) for recognizing handwritten digits (`0`–`9`) using a **Convolutional Neural Network (CNN)** built with **TensorFlow/Keras** on the **MNIST** dataset, designed to connect cleanly to a **Streamlit** web interface.

> **Current Status:** ML backend implemented, trained, evaluated (**99.15% test accuracy**), and covered by unit tests. The Streamlit frontend (`app/`) is being developed separately.

---

## Project Overview

This repository separates the **ML backend**, **saved model**, **evaluation charts**, **tests**, and **frontend UI** so teammates can work in parallel:

- Loads and preprocesses the 70,000-image MNIST dataset (`54,000` train / `6,000` validation / `10,000` unseen test).
- Trains a lightweight CNN (`225,034` trainable parameters) with `EarlyStopping` and `ModelCheckpoint`.
- Saves the trained model to `models/digit_cnn.keras` (explicitly tracked in Git via `!models/digit_cnn.keras`).
- Generates training curves and a 10×10 confusion matrix under `docs/images/`.
- Exposes a reusable `predict_digit(image)` helper in `src/predict.py` that returns `{"digit": int, "confidence": float}`.

---

## Tech Stack

- **Language:** Python (verified on Python `3.14.7`)
- **Deep Learning:** TensorFlow `2.22.1` / Keras `3.16.0` (CNN)
- **Dataset:** MNIST (handwritten digits `0`–`9`, `28×28` grayscale)
- **Numerical & ML Utilities:** NumPy (`>=1.24.0,<2.6`), scikit-learn
- **Image Processing:** Pillow, OpenCV
- **Visualization:** Matplotlib, Seaborn
- **Web Interface:** Streamlit (frontend developed separately under `app/`)

---

## Project Structure

```text
codealpha_handwritten_character_recognition/
├── app/                            # Streamlit web interface (developed separately)
│   ├── assets/                     # Static UI assets (icons, images, custom CSS)
│   └── .gitkeep
├── data/                           # Dataset storage and sample images
│   ├── raw/                        # Raw dataset files (gitignored)
│   ├── processed/                  # Preprocessed caches (gitignored)
│   └── samples/                    # Sample handwritten images for manual testing
├── docs/                           # Project documentation and reports
│   └── images/
│       ├── confusion_matrix.png    # Generated MNIST test confusion matrix
│       └── training_curves.png     # Generated accuracy & loss curves
├── models/
│   └── digit_cnn.keras             # Trained CNN model (~2.62 MB, tracked in Git)
├── notebooks/                      # Optional Jupyter notebooks for EDA/experiments
├── src/                            # Core Python backend package
│   ├── __init__.py
│   ├── predict.py                  # Reusable predict_digit(image) inference API
│   ├── data/
│   │   ├── __init__.py
│   │   └── mnist_loader.py         # MNIST download, normalization & stratified split
│   ├── model/
│   │   ├── __init__.py
│   │   ├── cnn_model.py            # CNN architecture & compilation
│   │   └── train.py                # End-to-end training, evaluation & plot script
│   └── utils/
│       ├── __init__.py
│       ├── image_utils.py          # Preprocessing for uploads & drawing canvases
│       └── visualization.py        # Accuracy/loss curves & confusion matrix plots
├── tests/
│   └── test_backend.py             # Unit tests for CNN, preprocessing & predict_digit
├── .gitignore                      # Git ignore rules (includes !models/digit_cnn.keras)
├── requirements.txt                # Python package dependencies
└── README.md                       # Project documentation
```

---

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/sriganeshveeramasi-creator/codealpha_handwritten_character_recognition.git
   cd codealpha_handwritten_character_recognition
   ```

2. **Create and activate a virtual environment (`.venv`):**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies inside `.venv`:**
   ```bash
   pip install -r requirements.txt
   ```

> **Compatibility note:** TensorFlow `2.22+` supports Python `3.10`–`3.14`. `requirements.txt` pins `numpy>=1.24.0,<2.6` because NumPy `2.6.0` introduces a `np.issubdtype` built-in type change that causes an `AttributeError` when importing TensorFlow `2.22.1`.

---

## Training the CNN Model

A pre-trained model is already committed at `models/digit_cnn.keras`. To retrain it from scratch:

```bash
python -m src.model.train
```

Optional flags:

```bash
python -m src.model.train --epochs 10 --batch-size 128 --validation-split 0.1
```

Running training will:
1. Download/load MNIST and create a balanced train/validation split (`54,000` / `6,000`) plus `10,000` unseen test images.
2. Build and train the CNN with `EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)` and `ModelCheckpoint`.
3. Save the trained model to `models/digit_cnn.keras`.
4. Evaluate test accuracy and loss, print a classification report, and save:
   - `docs/images/training_curves.png`
   - `docs/images/confusion_matrix.png`

---

## Prediction API Usage

Import and call `predict_digit(image)` from `src/predict.py`:

```python
from src.predict import predict_digit

result = predict_digit(image)
digit = result["digit"]            # int: 0-9
confidence = result["confidence"]  # float: 0.0-1.0 (e.g., 0.9942 -> 99.42%)
```

- **Supported input types:** `PIL.Image.Image`, `numpy.ndarray`, file path (`str` or `pathlib.Path`), raw `bytes`, or file-like stream (`BytesIO`).
- **Automatic preprocessing (`src/utils/image_utils.py`):** Safely handles transparent `RGBA` drawing canvases, converts to grayscale, auto-inverts dark-on-light images, crops around the digit, resizes to fit `20×20` (preserving aspect ratio), centers on a `28×28` black canvas, and normalizes pixels to `[0.0, 1.0]`.
- **UI tip for blank canvases:** Softmax always assigns probabilities across `0`–`9`, so a completely blank image returns a low confidence score (`~0.13`) without crashing. Your Streamlit UI can check for a blank canvas or low confidence (e.g., `< 0.5`) and prompt the user to draw or upload a digit.

---

## Model Architecture & Actual Evaluation Results

### CNN Architecture (`digit_cnn`)

| Layer | Output Shape | Parameters |
| :--- | :--- | ---: |
| `Conv2D(32, 3×3, relu)` | `(None, 26, 26, 32)` | 320 |
| `MaxPooling2D(2×2)` | `(None, 13, 13, 32)` | 0 |
| `Conv2D(64, 3×3, relu)` | `(None, 11, 11, 64)` | 18,496 |
| `MaxPooling2D(2×2)` | `(None, 5, 5, 64)` | 0 |
| `Flatten` | `(None, 1600)` | 0 |
| `Dropout(0.3)` | `(None, 1600)` | 0 |
| `Dense(128, relu)` | `(None, 128)` | 204,928 |
| `Dropout(0.3)` | `(None, 128)` | 0 |
| `Dense(10, softmax)` | `(None, 10)` | 1,290 |
| **Total (all trainable)** | | **225,034** |

Compiled with `Adam` optimizer and `sparse_categorical_crossentropy` loss. Trained for **10 epochs** (`batch_size=128`, CPU runtime ~1m 45s; best epoch: 10).

### Overall Performance

| Split | Images | Accuracy | Loss |
| :--- | ---: | ---: | ---: |
| **Train (Epoch 10)** | 54,000 | **99.14%** | `0.0262` |
| **Validation (Epoch 10)** | 6,000 | **99.03%** | `0.0349` |
| **Test (unseen)** | 10,000 | **99.15%** | `0.0275` |

Out of **10,000** unseen test images, **9,915** were predicted correctly (**85** errors). The top confusion pairs were `2 → 7` (10×), `8 → 9` (5×), `6 → 0` (5×), `4 → 9` (5×), and `1 → 3` (5×).

### Per-Digit Test Metrics (Classification Report)

| Digit | Precision | Recall | F1-Score | Support |
| :---: | :---: | :---: | :---: | :---: |
| 0 | 0.9919 | 0.9969 | 0.9944 | 980 |
| 1 | 0.9965 | 0.9947 | 0.9956 | 1,135 |
| 2 | 0.9990 | 0.9845 | 0.9917 | 1,032 |
| 3 | 0.9853 | 0.9960 | 0.9906 | 1,010 |
| 4 | 0.9949 | 0.9908 | 0.9929 | 982 |
| 5 | 0.9910 | 0.9922 | 0.9916 | 892 |
| 6 | 0.9937 | 0.9875 | 0.9906 | 958 |
| 7 | 0.9808 | 0.9951 | 0.9879 | 1,028 |
| 8 | 0.9938 | 0.9887 | 0.9913 | 974 |
| 9 | 0.9881 | 0.9881 | 0.9881 | 1,009 |
| **Macro / Weighted Avg** | **0.9915** | **0.9915** | **0.9915** | **10,000** |

### Training Curves

![MNIST CNN Training Curves](docs/images/training_curves.png)

### Confusion Matrix (10,000 Unseen Test Digits)

![MNIST Test Confusion Matrix](docs/images/confusion_matrix.png)

---

## Running Unit Tests

Tests use Python's built-in `unittest` module (no extra packages needed):

```bash
python -m unittest discover -s tests -v
```

They verify:
- CNN architecture, parameter count, optimizer/loss configuration, and softmax sum-to-one behavior.
- Model save/reload round-trip accuracy and caching / missing-model error handling.
- MNIST and user-image preprocessing (including blank canvases and invalid input errors).
- `predict_digit(image)` output dictionary schema and predictions across MNIST samples and multiple image input formats (`NumPy`, `PIL`, `RGB`, `RGBA`, `bytes`, `BytesIO`, file paths).

---

## Roadmap

- [x] Initialize clean project folder structure, `requirements.txt`, `.gitignore`, and `README.md`
- [x] Implement MNIST dataset loader and preprocessing pipeline (`src/data/mnist_loader.py`)
- [x] Build, train, and evaluate the CNN model (`src/model/`), saving `models/digit_cnn.keras`
- [x] Add image preprocessing, visualization utilities (`src/utils/`), and `src/predict.py` API
- [x] Add unit tests (`tests/test_backend.py`) and update documentation (`README.md`)
- [ ] Integrate the Streamlit web interface (`app/`)

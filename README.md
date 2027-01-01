# Handwritten Character Recognition (CNN + MNIST)

A beginner-friendly Machine Learning internship project for recognizing handwritten digits using a **Convolutional Neural Network (CNN)** built with **TensorFlow/Keras** on the **MNIST** dataset, served through an interactive **Streamlit** web interface.

> **Current Status:** Initial repository structure and setup files created. Model training and the Streamlit web application have not been implemented yet.

---

## Tech Stack

- **Language:** Python
- **Deep Learning:** TensorFlow / Keras (CNN)
- **Dataset:** MNIST (handwritten digits `0`–`9`)
- **Image Processing:** Pillow, OpenCV, NumPy
- **Visualization & Evaluation:** Matplotlib, Seaborn, scikit-learn
- **Web Interface:** Streamlit

---

## Project Structure

```text
codealpha_handwritten_character_recognition/
├── app/                     # Streamlit web interface
│   ├── assets/              # Static UI assets (icons, images, custom CSS)
│   └── .gitkeep
├── data/                    # Dataset storage and sample images
│   ├── raw/                 # Raw downloaded dataset files (gitignored)
│   ├── processed/           # Preprocessed data caches (gitignored)
│   └── samples/             # Sample handwritten images for manual testing
├── docs/                    # Project documentation and reports
│   ├── images/              # Screenshots, diagrams, and evaluation charts
│   └── .gitkeep
├── models/                  # Saved trained models and metrics (gitignored)
│   └── .gitkeep
├── notebooks/               # Jupyter notebooks for EDA and experimentation
│   └── .gitkeep
├── src/                     # Core Python source package
│   ├── __init__.py
│   ├── data/                # Dataset loading & preprocessing modules
│   │   └── __init__.py
│   ├── model/               # CNN architecture, training & evaluation modules
│   │   └── __init__.py
│   └── utils/               # Shared helpers (image prep, plotting, config)
│       └── __init__.py
├── tests/                   # Automated unit tests
│   └── .gitkeep
├── .gitignore               # Files and folders excluded from Git
├── requirements.txt         # Python package dependencies
└── README.md                # Project documentation and overview
```

---

## Getting Started (Environment Setup)

1. **Clone the repository:**
   ```bash
   git clone https://github.com/sriganeshveeramasi-creator/codealpha_handwritten_character_recognition.git
   cd codealpha_handwritten_character_recognition
   ```

2. **Create and activate a virtual environment:**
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

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Planned Roadmap

- [x] Initialize clean project folder structure, `requirements.txt`, `.gitignore`, and `README.md`
- [ ] Implement MNIST dataset loader and preprocessing pipeline (`src/data/`)
- [ ] Build, train, and evaluate the CNN model (`src/model/`), saving trained artifacts to `models/`
- [ ] Add image preprocessing and visualization utilities (`src/utils/`)
- [ ] Build the interactive Streamlit web interface (`app/`)
- [ ] Add tests (`tests/`) and final documentation/screenshots (`docs/`)

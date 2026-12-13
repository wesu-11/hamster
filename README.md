# 🐹 Real-Time Expression & Hand Gesture Meme Overlay 🐹

Detect facial expressions and hand gestures in real-time using your webcam, and display corresponding hamster meme images alongside the video feed.

## Implementation Highlights & Current Status

- **Balanced Dataset:** Successfully collected and curated a perfectly balanced custom dataset of exactly 3,000 samples across 15 different gesture/expression classes (200 samples per class).
- **High-Accuracy Model Trained:** Trained a Random Forest Classifier that achieved an impressive **98.3% accuracy** on the test set. The pre-trained model is already saved and ready to use!
- **3D Feature Extraction Engine:** Built custom extraction logic to bypass CVZone's 2D limitations, pulling the raw `Z` (depth) coordinates directly from the MediaPipe engine to guarantee 1467 highly precise 3D data points per frame.
- **Extreme Performance Optimizations:** 
  - **Memory Caching:** Meme images are completely pre-loaded, pre-resized, and pre-blended during startup. This completely eliminates the need for heavy matrix math and pixel interpolation inside the live webcam loop.
  - **List Comprehensions:** Rewrote the massive coordinate extraction loops into hyper-fast C-level Python list comprehensions, resulting in a massive boost to CPU efficiency and FPS.
- **Sleek Live UI:** Engineered a clean, split-screen interface featuring a live, marker-less webcam feed on the left and a dynamically stretching full-panel meme overlay on the right (with a clean "Neutral" fallback state).

## Tech Stack

| Component | Library |
|-----------|---------|
| Video Capture | OpenCV |
| Face & Hand Landmarks | MediaPipe (via CVZone) |
| Classification | Scikit-Learn (RandomForestClassifier) |
| Serialization | Joblib 

## Setup

### Prerequisites

**Python 3.11** is required — pass it explicitly, do not rely on the system
default. The tested stack:

| Component | Version |
|-----------|---------|
| Python | 3.11 |
| MediaPipe | 0.10.21 |
| CVZone | 1.6.1 |
| NumPy | 1.26.4 |
| OpenCV | 4.11.0.86 |

### 1. Create and activate the virtual environment

The environment folder is always named `venv`, regardless of which Python
interpreter creates it.

**Linux / macOS**

```bash
python3.11 -m venv venv
source venv/bin/activate
```

Optional — using [`uv`](https://docs.astral.sh/uv/) instead of the stdlib
`venv` module:

```bash
uv venv venv --python 3.11
source venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
```

**Windows CMD**

```cmd
py -3.11 -m venv venv
venv\Scripts\activate.bat
```

### 2. Install dependencies

With the environment activated, `python` and `pip` resolve to the Python 3.11
interpreter inside `venv/`:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Or with `uv`:

```bash
uv pip install -r requirements.txt
```

Confirm the environment is consistent:

```bash
pip check
```

The `venv/` directory is git-ignored — never commit it.

### 3. Run the project

Run every command from the repository root with the environment activated.

**1) Collect landmarks** (webcam required):

```bash
python scripts/data_collection.py
```

Enter a Class ID (0–14), press `r` to record a burst of 100 samples, `q` to
quit. Rows are appended to `data/landmarks.csv`.

**2) Train the model:**

```bash
python scripts/train_model.py
```

Reads `data/landmarks.csv` and writes `models/gesture_model.pkl` plus
`models/label_encoder.pkl`.

**3) Real-time inference** (webcam required):

```bash
python scripts/run_inference.py
```

Press `q` to quit. Meme images live in `memes/`, named by class ID
(`0.jpg`, `1.png`, …).

### Troubleshooting

| Symptom | Fix |
|---------|-----|
| Wrong Python version, or `python3.11: command not found` | Create the env with `python3.11 -m venv venv` (Linux/macOS) or `py -3.11 -m venv venv` (Windows) |
| `AttributeError: module 'mediapipe' has no attribute 'solutions'` | MediaPipe is ≥ 0.10.30, which dropped the legacy API CVZone needs. Re-run `pip install -r requirements.txt` |
| `ResolutionImpossible` or a NumPy conflict | Use Python 3.11 and install `requirements.txt` unmodified — do not pre-install a different NumPy |
| `ModuleNotFoundError: utils` | Run from the repository root, e.g. `python scripts/run_inference.py` |
| `[ERROR] Could not open webcam.` | Close other apps using the camera and check OS camera permissions |
| Stale `venv311/` folder | Safe to ignore or delete — `venv/` is canonical (both are git-ignored) |

## Project Workflow

1. **Landmark Acquisition**
   Capture facial and hand landmark coordinates for 15 classes (0–14) using `scripts/data_collection.py`. This generates the raw coordinate data required for the training set.

2. **Model Training**
   Process the captured landmarks through `scripts/train_model.py`. The script shuffles the data, trains a **Random Forest classifier**, and exports the serialized model to the `models/` directory.

3. **Asset Mapping**
   Populate the `memes/` directory with image files. Each file must be named to match its corresponding integer Class ID (e.g., `0.jpg`, `1.png`) to link specific gestures to visual outputs.

4. **Real-Time Detection**
   Execute `scripts/run_inference.py` to launch the live detector. The system performs real-time coordinate extraction, passes data through the model, and displays the mapped meme in a dual-pane interface.

## System Architecture & Logic

*   **Geometric Feature Extraction**: Utilizes CVZone and MediaPipe to track 489 total landmarks (468 facial, 21 hand) per frame.
*   **Depth-Aware Processing**: Integrates raw Z-coordinate data from the MediaPipe engine to maintain 3D accuracy in gesture recognition.
*   **Coordinate Normalization**: Applies a relative-positioning transform (Nose/Wrist origin) to ensure gestures are detected regardless of the user's distance or position on screen.
*   **Random Forest Inference**: Processes a 1,467-dimensional feature vector to classify inputs into 15 distinct expression categories.
*   **Temporal Smoothing**: Employs a rolling majority-vote algorithm over 10 frames to filter prediction noise and stabilize visual output.
*   **Dynamic Image Composite**: Performs real-time resizing and alpha-blending to overlay the selected meme onto the interface.

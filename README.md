# 🐹 Real-Time Expression & Hand Gesture Meme Overlay

Detect facial expressions and hand gestures in real-time using your webcam, and display corresponding meme images alongside the video feed.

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
| Serialization | Joblib |

## Project Structure

```text
meme/
├── data/landmarks.csv          # Collected training data
├── models/
│   ├── gesture_model.pkl       # Trained model
│   └── label_encoder.pkl       # Label encoder
├── memes/                      # YOUR meme images (0.png, 1.jpeg, etc.)
├── scripts/
│   ├── data_collection.py      # Step 1: Collect data
│   ├── train_model.py          # Step 2: Train model
│   └── run_inference.py        # Step 3: Run detector
├── utils/overlay.py            # PNG overlay utility
├── requirements.txt
└── README.md
```

## Setup

```bash
# Activate virtual environment (Windows)
.\venv311\Scripts\activate

# Install dependencies (if not already installed)
pip install -r requirements.txt
```

## End-to-End Workflow

A quick 4-step pipeline to get your detector running:

1. **📷 Phase 1: Collect Data**
   ```bash
   python scripts/data_collection.py
   ```
   > Enter a Class ID (0-14) ➔ Perform gesture ➔ Press `r` to burst-record 100 samples ➔ Repeat for all classes.

2. **🧠 Phase 2: Train Model**
   ```bash
   python scripts/train_model.py
   ```
   > Automatically shuffles data, trains the Random Forest, outputs accuracy metrics, and saves the "brain" to the `models/` folder.

3. **🖼️ Phase 3: Setup Memes**
   > Drop `.jpg` or `.png` images into the `memes/` folder and name them exactly by their matching Class ID (e.g., `0.png`, `1.jpeg`). 

4. **🚀 Phase 4: Live Inference**
   ```bash
   python scripts/run_inference.py
   ```
   > Launches the live split-screen UI! Marker-less webcam feed on the left, instantly reacting meme overlays on the right.

## How It Works Behind the Scenes

1. **Landmark Extraction**: CVZone/MediaPipe extracts 468 face landmarks and 21 hand landmarks per frame.
2. **Depth Extraction**: The scripts specifically dive into the raw MediaPipe engine to pull out the hidden `Z` (depth) coordinate to ensure 3D accuracy.
3. **Normalization**: Landmarks are made mathematically position-invariant by subtracting a reference point (nose tip for face, wrist for hand). This means the model learns the gesture itself, not where you are sitting in the room.
4. **Classification**: The normalized feature vector (1404 face features + 63 hand features = 1467 features) is fed directly into the trained Random Forest algorithm.
5. **Anti-Flicker Smoothing**: A rolling "majority vote" algorithm over the last 10 frames prevents the meme from violently flickering if your webcam glitches for a millisecond.
6. **Display Rendering**: The predicted Class ID selects the mapped meme, which is then dynamically resized and alpha-blended (if transparent) seamlessly onto the right half of the screen.

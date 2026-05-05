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

### Phase 1: Data Collection (The "Teaching" Phase)

```bash
python scripts/data_collection.py
```

1. The script will ask you for a **Class ID** (0 to 14).
2. Perform your expression/gesture in front of the camera.
3. Press **`r`** to start a **burst capture**. It will automatically record 100 samples over a few seconds while displaying a progress bar.
4. Repeat this process to gather 150–200+ samples for all 15 classes to ensure a balanced dataset.
5. Press **`q`** to quit.

### Phase 2: Model Training (The "Learning" Phase)

```bash
python scripts/train_model.py
```

The script will automatically shuffle your dataset to prevent bias, train a Random Forest model on your 15 classes, and output the accuracy, classification report, and confusion matrix. The "brain" is then saved to the `models/` folder.

### Phase 3: Setup Memes (The "Creative" Phase)

Place your meme images in the `memes/` folder. They must be named exactly with the corresponding integer Class IDs:

```text
memes/
├── 0.jpeg
├── 1.png
├── 2.jpg
└── ...
```

Both `.png` (with transparency) and `.jpg`/`.jpeg` are supported. If a Class ID doesn't have a meme mapped to it, the app will simply display "Neutral".

### Phase 4: Live Inference (The "Playing" Phase)

```bash
python scripts/run_inference.py
```

- **Left half**: Clean live webcam feed displaying your detected Class ID in a neat banner.
- **Right half**: The mapped meme image stretched to perfectly fill the panel!
- Press **`q`** to quit.

## How It Works Behind the Scenes

1. **Landmark Extraction**: CVZone/MediaPipe extracts 468 face landmarks and 21 hand landmarks per frame.
2. **Depth Extraction**: The scripts specifically dive into the raw MediaPipe engine to pull out the hidden `Z` (depth) coordinate to ensure 3D accuracy.
3. **Normalization**: Landmarks are made mathematically position-invariant by subtracting a reference point (nose tip for face, wrist for hand). This means the model learns the gesture itself, not where you are sitting in the room.
4. **Classification**: The normalized feature vector (1404 face features + 63 hand features = 1467 features) is fed directly into the trained Random Forest algorithm.
5. **Anti-Flicker Smoothing**: A rolling "majority vote" algorithm over the last 10 frames prevents the meme from violently flickering if your webcam glitches for a millisecond.
6. **Display Rendering**: The predicted Class ID selects the mapped meme, which is then dynamically resized and alpha-blended (if transparent) seamlessly onto the right half of the screen.

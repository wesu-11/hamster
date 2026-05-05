# 🐹 Real-Time Expression & Hand Gesture Meme Overlay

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

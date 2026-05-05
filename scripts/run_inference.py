"""
run_inference.py — Real-time expression & hand gesture detection with meme overlay.

Usage:
    python scripts/run_inference.py

Layout:
    Left half  → live webcam feed with landmarks drawn
    Right half → corresponding meme image (alpha-blended)

Meme Mapping:
    Place meme images in memes/ named by class ID: 0.png, 1.jpg, 2.png, etc.
    The script auto-discovers them by matching filenames to class IDs.

Controls:
    q → quit
"""

import os
import sys
import collections

import cv2
import numpy as np
import joblib
from cvzone.FaceMeshModule import FaceMeshDetector
from cvzone.HandTrackingModule import HandDetector

# Add project root to path so we can import utils
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.overlay import overlay_png

# ──────────────────────────── CONFIG ────────────────────────────
BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
MODEL_PATH = os.path.join(BASE_DIR, "models", "gesture_model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "models", "label_encoder.pkl")
MEME_DIR = os.path.join(BASE_DIR, "memes")

NUM_FACE_LANDMARKS = 468   # each has (x, y, z) → 1404 values
NUM_HAND_LANDMARKS = 21    # each has (x, y, z) → 63 values

# Prediction smoothing — majority vote over last N frames
SMOOTHING_WINDOW = 10

# Display window size
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 480


# ──────────────────────── HELPERS ───────────────────────────────
def normalize_face_landmarks(face_landmarks, raw_face, img_w):
    """
    Normalize 468 face landmarks relative to nose tip (index 1).
    CVZone FaceMesh returns [x, y] per landmark (2D only).
    Extracts z from the raw mediapipe results.
    Returns a flat list of length 468 * 3 = 1404.
    """
    if not face_landmarks or not raw_face or len(face_landmarks) < 2:
        return [0.0] * (NUM_FACE_LANDMARKS * 3)

    ref = face_landmarks[1]
    rx, ry = float(ref[0]), float(ref[1])
    rz = float(raw_face.landmark[1].z * img_w)

    flat = []
    for i, lm in enumerate(face_landmarks[:NUM_FACE_LANDMARKS]):
        x = float(lm[0]) - rx
        y = float(lm[1]) - ry
        z = float(raw_face.landmark[i].z * img_w) - rz
        flat.extend([x, y, z])
    return flat


def normalize_hand_landmarks(hand_landmarks):
    """
    Normalize 21 hand landmarks relative to wrist (index 0).
    CVZone HandDetector returns [x, y, z] per landmark (3D).
    Returns a flat list of length 21 * 3 = 63.
    """
    if not hand_landmarks or len(hand_landmarks) == 0:
        return [0.0] * (NUM_HAND_LANDMARKS * 3)

    ref = hand_landmarks[0]
    rx, ry, rz = float(ref[0]), float(ref[1]), float(ref[2])

    flat = []
    for lm in hand_landmarks[:NUM_HAND_LANDMARKS]:
        x = float(lm[0]) - rx
        y = float(lm[1]) - ry
        z = float(lm[2]) - rz
        flat.extend([x, y, z])
    return flat


def load_meme_images(meme_dir, class_ids):
    """
    Load meme images from the memes/ directory.
    Looks for files named by class ID: 0.png, 1.jpg, 2.png, etc.
    Returns a dict: { class_id (int): numpy_array (BGRA or BGR) }
    """
    memes = {}
    for cid in class_ids:
        for ext in [".jpeg", ".jpg", ".png"]:
            path = os.path.join(meme_dir, str(cid) + ext)
            if os.path.isfile(path):
                img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
                if img is not None:
                    memes[cid] = img
                    print(f"  ✓ Loaded meme: {cid}{ext}")
                break
        if cid not in memes:
            print(f"  ✗ Missing meme for class: {cid}")
    return memes


def majority_vote(predictions):
    """Return the most common prediction in the deque."""
    if not predictions:
        return None
    counter = collections.Counter(predictions)
    return counter.most_common(1)[0][0]


# ──────────────────────── MAIN ──────────────────────────────────
def main():
    # ── Load model ──
    if not os.path.isfile(MODEL_PATH) or not os.path.isfile(ENCODER_PATH):
        print("[ERROR] Trained model not found.")
        print("  → Run train_model.py first.")
        sys.exit(1)

    print("Loading model...")
    clf = joblib.load(MODEL_PATH)
    le = joblib.load(ENCODER_PATH)
    class_ids = list(le.classes_)
    print(f"  Classes: {class_ids}")

    # ── Load meme images ──
    print("Loading meme images...")
    memes = load_meme_images(MEME_DIR, class_ids)

    # ── Open webcam ──
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam.")
        sys.exit(1)

    face_detector = FaceMeshDetector(maxFaces=1)
    hand_detector = HandDetector(maxHands=1, detectionCon=0.7)

    prediction_history = collections.deque(maxlen=SMOOTHING_WINDOW)

    # Color palette — cycling colors for 15 classes
    COLOR_PALETTE = [
        (0, 200, 100), (200, 100, 0), (0, 180, 255), (200, 0, 200),
        (180, 180, 180), (100, 255, 100), (255, 100, 100), (100, 100, 255),
        (0, 255, 255), (255, 255, 0), (128, 0, 255), (255, 128, 0),
        (0, 128, 128), (128, 128, 0), (255, 0, 128),
    ]

    print("\n╔══════════════════════════════════════════════╗")
    print("║   REAL-TIME GESTURE & EXPRESSION DETECTOR   ║")
    print("║   Press Q to quit                           ║")
    print("╚══════════════════════════════════════════════╝\n")

    while True:
        ret, frame = cap.read()
        cam_h, cam_w = frame.shape[:2]
        frame = cv2.flip(frame, 1)  # mirror

        # ── Detect landmarks ──
        frame, faces = face_detector.findFaceMesh(frame, draw=False)
        raw_face = None
        if faces and face_detector.results.multi_face_landmarks:
            raw_face = face_detector.results.multi_face_landmarks[0]
            
        face_flat = normalize_face_landmarks(faces[0] if faces else None, raw_face, cam_w)

        hands, frame = hand_detector.findHands(frame, draw=False)
        hand_lm = hands[0]["lmList"] if hands else None
        hand_flat = normalize_hand_landmarks(hand_lm)

        # ── Predict ──
        features = np.array(face_flat + hand_flat, dtype=np.float32).reshape(1, -1)
        pred_class = clf.predict(features)[0]

        prediction_history.append(pred_class)
        smoothed_class = majority_vote(prediction_history)

        # ── Build the display ──
        half_w = DISPLAY_WIDTH // 2
        half_h = DISPLAY_HEIGHT

        # Left panel: resize webcam frame
        left_panel = cv2.resize(frame, (half_w, half_h))

        # Draw label banner on the left panel
        color_idx = int(smoothed_class) % len(COLOR_PALETTE)
        color = COLOR_PALETTE[color_idx]
        cv2.rectangle(left_panel, (0, half_h - 50), (half_w, half_h), (30, 30, 30), -1)
        cv2.putText(left_panel, f"Detected: Class {smoothed_class}",
                    (15, half_h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

        # Right panel: meme image
        right_panel = np.zeros((half_h, half_w, 3), dtype=np.uint8)

        if smoothed_class is not None and smoothed_class in memes:
            meme_img = memes[smoothed_class]
            meme_h, meme_w = meme_img.shape[:2]
            # Stretch meme to cover the whole right panel
            new_w = half_w
            new_h = half_h
            mx = 0
            my = 0
            right_panel = overlay_png(right_panel, meme_img, mx, my, new_w, new_h)
        else:
            cv2.putText(right_panel, "Neutral",
                        (half_w // 2 - 60, half_h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2)

        # Concatenate left + right
        display = np.hstack([left_panel, right_panel])

        cv2.imshow("Expression & Gesture Detector", display)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Goodbye!")


if __name__ == "__main__":
    main()

"""
data_collection.py — Collect face + hand landmarks with burst capture for 15 classes.

Usage:
    python scripts/data_collection.py

Workflow:
    1. The script asks for a Class ID (0–14) at startup.
    2. A live webcam preview is shown.
    3. Press 'r' to start a burst recording of 100 samples (~0.1s apart).
    4. A progress bar is displayed on-screen during recording.
    5. Press 'r' again after it finishes to record another burst.
    6. Press 'q' to quit.

CSV Format:
    class_id, face_0_x, face_0_y, ..., face_467_y, hand_0_x, hand_0_y, hand_0_z, ..., hand_20_z
    (appends to data/landmarks.csv without overwriting)

Notes:
    - CVZone FaceMeshDetector returns 2D landmarks [x, y] per point (468 points).
    - CVZone HandDetector returns 3D landmarks [x, y, z] per point (21 points).
"""

import os
import sys
import csv
import time

import cv2
from cvzone.FaceMeshModule import FaceMeshDetector
from cvzone.HandTrackingModule import HandDetector

# ──────────────────────────── CONFIG ────────────────────────────
NUM_FACE_LANDMARKS = 468   # each has (x, y, z) → 1404 values
NUM_HAND_LANDMARKS = 21    # each has (x, y, z) → 63 values
BURST_COUNT = 100          # samples per burst
BURST_INTERVAL = 0.1       # seconds between each sample in a burst
NUM_CLASSES = 15           # classes 0–14

OUTPUT_CSV = os.path.join(os.path.dirname(__file__), "..", "data", "landmarks.csv")


# ──────────────────────── HELPERS ───────────────────────────────
def normalize_face_landmarks(face_landmarks, raw_face, img_w):
    """
    Normalize 468 face landmarks relative to landmark 1 (nose tip).
    CVZone FaceMesh returns [x, y] per landmark (2D only).
    Extracts z from the raw mediapipe results.
    Returns a flat list of length 468 * 3 = 1404.
    """
    if not face_landmarks or not raw_face or len(face_landmarks) < 2:
        return [0.0] * (NUM_FACE_LANDMARKS * 3)

    ref = face_landmarks[1]  # nose tip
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
    Normalize 21 hand landmarks relative to landmark 0 (wrist).
    CVZone HandDetector returns [x, y, z] per landmark (3D).
    Returns a flat list of length 21 * 3 = 63.
    """
    if not hand_landmarks or len(hand_landmarks) == 0:
        return [0.0] * (NUM_HAND_LANDMARKS * 3)

    ref = hand_landmarks[0]  # wrist
    rx, ry, rz = float(ref[0]), float(ref[1]), float(ref[2])

    flat = []
    for lm in hand_landmarks[:NUM_HAND_LANDMARKS]:
        x = float(lm[0]) - rx
        y = float(lm[1]) - ry
        z = float(lm[2]) - rz
        flat.extend([x, y, z])
    return flat


def build_header():
    """Build CSV header: class_id, face_0_x, face_0_y, ..., hand_20_z"""
    cols = ["class_id"]
    for i in range(NUM_FACE_LANDMARKS):
        cols.extend([f"face_{i}_x", f"face_{i}_y", f"face_{i}_z"])
    for i in range(NUM_HAND_LANDMARKS):
        cols.extend([f"hand_{i}_x", f"hand_{i}_y", f"hand_{i}_z"])
    return cols


def draw_progress_bar(frame, current, total, x=30, y=50, bar_w=300, bar_h=30):
    """Draw a progress bar on the frame."""
    if total <= 0:
        return
    progress = current / total
    filled_w = int(bar_w * progress)

    # Background bar (dark gray)
    cv2.rectangle(frame, (x, y), (x + bar_w, y + bar_h), (50, 50, 50), -1)
    # Filled portion (green gradient)
    color = (0, int(100 + 155 * progress), 50)
    cv2.rectangle(frame, (x, y), (x + filled_w, y + bar_h), color, -1)
    # Border
    cv2.rectangle(frame, (x, y), (x + bar_w, y + bar_h), (200, 200, 200), 2)
    # Text
    text = f"Recording {current}/{total}"
    cv2.putText(frame, text, (x + 10, y + bar_h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


# ──────────────────────── MAIN ──────────────────────────────────
def main():
    # ── Ask for Class ID ──
    print("╔══════════════════════════════════════════════╗")
    print("║   LANDMARK DATA COLLECTOR (15 Classes)      ║")
    print("╚══════════════════════════════════════════════╝")
    print()

    while True:
        try:
            class_id = int(input(f"Enter the Class ID you are recording (0-{NUM_CLASSES - 1}): "))
            if 0 <= class_id < NUM_CLASSES:
                break
            print(f"  ✗ Must be between 0 and {NUM_CLASSES - 1}.")
        except ValueError:
            print("  ✗ Please enter a valid integer.")

    print(f"\n  → Recording for Class ID: {class_id}")
    print("  → Press 'r' to start a burst of 100 samples")
    print("  → Press 'q' to quit\n")

    # ── Ensure output directory exists ──
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

    # ── Check if CSV already exists to decide whether to write header ──
    file_exists = os.path.isfile(OUTPUT_CSV) and os.path.getsize(OUTPUT_CSV) > 0

    csv_file = open(OUTPUT_CSV, "a", newline="")
    writer = csv.writer(csv_file)
    if not file_exists:
        writer.writerow(build_header())
        csv_file.flush()

    # ── Open webcam ──
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam.")
        csv_file.close()
        sys.exit(1)

    face_detector = FaceMeshDetector(maxFaces=1)
    hand_detector = HandDetector(maxHands=1, detectionCon=0.7)

    total_saved = 0
    recording = False
    burst_current = 0
    last_capture_time = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)  # mirror
        cam_h, cam_w = frame.shape[:2]

        # ── Detect landmarks ──
        frame, faces = face_detector.findFaceMesh(frame, draw=True)
        raw_face = None
        if faces and face_detector.results.multi_face_landmarks:
            raw_face = face_detector.results.multi_face_landmarks[0]
            
        face_flat = normalize_face_landmarks(faces[0] if faces else None, raw_face, cam_w)

        hands, frame = hand_detector.findHands(frame, draw=True)
        hand_lm = hands[0]["lmList"] if hands else None
        hand_flat = normalize_hand_landmarks(hand_lm)

        # ── Handle burst recording ──
        if recording:
            now = time.time()
            if now - last_capture_time >= BURST_INTERVAL:
                row = [class_id] + face_flat + hand_flat
                writer.writerow(row)
                burst_current += 1
                total_saved += 1
                last_capture_time = now

                if burst_current >= BURST_COUNT:
                    recording = False
                    csv_file.flush()
                    print(f"  ✓ Burst complete! {BURST_COUNT} samples saved. "
                          f"(Total: {total_saved})")

        # ── Draw UI overlay ──
        # Top info banner
        cv2.rectangle(frame, (0, 0), (cam_w, 100), (30, 30, 30), -1)

        cv2.putText(frame, f"Class ID: {class_id}", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2)
        cv2.putText(frame, f"Total Saved: {total_saved}", (15, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        if recording:
            # Progress bar during burst capture
            draw_progress_bar(frame, burst_current, BURST_COUNT,
                              x=30, y=40, bar_w=cam_w - 60, bar_h=30)
            # Red recording indicator
            cv2.circle(frame, (cam_w - 30, 25), 12, (0, 0, 255), -1)
            cv2.putText(frame, "REC", (cam_w - 70, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        else:
            cv2.putText(frame, "Press 'R' to record  |  'Q' to quit",
                        (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (150, 255, 150), 1)

        cv2.imshow("Data Collection", frame)

        # ── Handle key presses ──
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("r") and not recording:
            recording = True
            burst_current = 0
            last_capture_time = 0.0  # capture immediately on first frame
            print(f"  ▶ Burst recording started for Class {class_id}...")

    csv_file.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"\n✓ Done! Saved {total_saved} total samples to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()

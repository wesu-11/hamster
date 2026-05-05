"""
train_model.py — Train a RandomForestClassifier on collected landmark data.

Usage:
    python scripts/train_model.py

Reads:  data/landmarks.csv  (class_id + flattened landmarks)
Saves:  models/gesture_model.pkl   (trained RandomForest)
        models/label_encoder.pkl   (class_id ↔ label mapping)
"""

import os
import sys

import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ──────────────────────────── CONFIG ────────────────────────────
BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
CSV_PATH = os.path.join(BASE_DIR, "data", "landmarks.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "gesture_model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "models", "label_encoder.pkl")

TEST_SIZE = 0.2
RANDOM_STATE = 42
N_ESTIMATORS = 100


# ──────────────────────── MAIN ──────────────────────────────────
def main():
    # ── Load data ──
    if not os.path.isfile(CSV_PATH):
        print(f"[ERROR] Data file not found: {CSV_PATH}")
        print("  → Run data_collection.py first to gather landmark data.")
        sys.exit(1)

    print("Loading data...")
    df = pd.read_csv(CSV_PATH)
    print(f"  Loaded {len(df)} samples with {len(df.columns) - 1} features.")

    # ── Shuffle the dataset ──
    df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    # ── Check class distribution ──
    print("\nClass distribution:")
    print(df["class_id"].value_counts().sort_index().to_string())

    # ── Separate features and labels ──
    X = df.drop(columns=["class_id"]).values.astype(np.float32)
    y = df["class_id"].values.astype(int)

    # ── Build a LabelEncoder from the class IDs present ──
    le = LabelEncoder()
    le.fit(y)
    print(f"\nClasses found: {list(le.classes_)}")

    # ── Train / test split ──
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"Train: {len(X_train)}  |  Test: {len(X_test)}")

    # ── Train Random Forest ──
    print("\nTraining RandomForestClassifier...")
    clf = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    # ── Evaluate ──
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n{'=' * 50}")
    print(f"  Accuracy: {acc:.4f}")
    print(f"{'=' * 50}")

    # Build target names from classes present
    target_names = [str(c) for c in le.classes_]

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # ── Save model and encoder ──
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    joblib.dump(clf, MODEL_PATH)
    joblib.dump(le, ENCODER_PATH)

    print(f"\n✓ Model saved to:   {MODEL_PATH}")
    print(f"✓ Encoder saved to: {ENCODER_PATH}")


if __name__ == "__main__":
    main()

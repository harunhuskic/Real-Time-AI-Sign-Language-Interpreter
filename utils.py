"""Shared helpers for the Real-Time ASL Sign Language Interpreter."""

from __future__ import annotations

import os
import pickle
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


def _require_numpy():
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError("NumPy is required for landmark processing.") from exc
    return np


def _require_cv2():
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("OpenCV is required. Install requirements.txt first.") from exc
    return cv2


def _require_mediapipe():
    try:
        import mediapipe as mp
    except ImportError as exc:
        raise ImportError("MediaPipe is required. Install requirements.txt first.") from exc
    return mp


def canonicalize_label(label: str) -> str:
    """Normalize Kaggle folder names into model labels."""
    normalized = label.strip().upper().replace("-", "_").replace(" ", "_")
    aliases = {
        "DEL": "DELETE",
        "DELETE": "DELETE",
        "SPACE": "SPACE",
        "NOTHING": "NOTHING",
    }
    return aliases.get(normalized, normalized)


def _as_landmark_list(landmarks: Any) -> list[Any]:
    if hasattr(landmarks, "landmark"):
        return list(landmarks.landmark)
    return list(landmarks)


def normalize_landmarks(landmarks: Any):
    """
    Convert 21 MediaPipe landmarks into a wrist-relative, scale-normalized 63-value array.

    The output order is x0, y0, z0, x1, y1, z1, ..., x20, y20, z20.
    """
    np = _require_numpy()
    landmark_list = _as_landmark_list(landmarks)

    if len(landmark_list) != 21:
        raise ValueError(f"Expected 21 hand landmarks, received {len(landmark_list)}.")

    points = np.asarray([[point.x, point.y, point.z] for point in landmark_list], dtype=np.float32)
    relative = scale_normalize_points(points)
    return relative.reshape(-1).astype(np.float32)


def scale_normalize_points(points, eps: float = 1e-6):
    """
    Make landmarks invariant to hand position and approximate hand size.

    The wrist is used as the origin. The primary scale is wrist to middle-finger MCP
    landmark 9, with a max-distance fallback for unusual detections.
    """
    np = _require_numpy()
    points = np.asarray(points, dtype=np.float32).reshape(21, 3)
    relative = points - points[0]
    palm_scale = float(np.linalg.norm(relative[9]))
    fallback_scale = float(np.max(np.linalg.norm(relative, axis=1)))
    scale = palm_scale if palm_scale > eps else fallback_scale
    if scale <= eps:
        return relative
    return relative / scale


def extract_landmarks(image, hands_model):
    """
    Extract normalized hand landmarks from a BGR image.

    Returns a 63-value NumPy array, or None when no hand is detected.
    """
    cv2 = _require_cv2()

    if image is None:
        return None

    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands_model.process(rgb_image)

    if not results.multi_hand_landmarks:
        return None

    return normalize_landmarks(results.multi_hand_landmarks[0])


def get_bounding_box(landmarks: Any, image_shape: tuple[int, ...], padding: int = 20):
    """Return an (x, y, w, h) bounding box around a detected hand."""
    landmark_list = _as_landmark_list(landmarks)
    height, width = image_shape[:2]

    xs = [int(point.x * width) for point in landmark_list]
    ys = [int(point.y * height) for point in landmark_list]

    x_min = max(min(xs) - padding, 0)
    y_min = max(min(ys) - padding, 0)
    x_max = min(max(xs) + padding, width - 1)
    y_max = min(max(ys) + padding, height - 1)

    return x_min, y_min, x_max - x_min, y_max - y_min


def draw_landmark_info(frame, landmarks: Any, prediction: str | None, confidence: float | None):
    """Draw MediaPipe landmarks, a hand bounding box, and a compact label."""
    cv2 = _require_cv2()
    mp = _require_mediapipe()

    annotated = frame.copy()
    mp_drawing = mp.solutions.drawing_utils
    mp_hands = mp.solutions.hands

    if hasattr(landmarks, "landmark"):
        mp_drawing.draw_landmarks(
            annotated,
            landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2),
        )

    x, y, w, h = get_bounding_box(landmarks, annotated.shape)
    cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)

    if prediction:
        conf = 0.0 if confidence is None else confidence
        label = f"{prediction} {conf:.0%}"
        text_y = max(y - 10, 25)
        cv2.putText(
            annotated,
            label,
            (x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    return annotated


def load_models(model_path: str | os.PathLike, encoder_path: str | os.PathLike, scaler_path: str | os.PathLike):
    """Load the Keras model, LabelEncoder, and StandardScaler from disk."""
    for path in (model_path, encoder_path, scaler_path):
        if not Path(path).exists():
            raise FileNotFoundError(f"Required model artifact not found: {path}")

    try:
        from tensorflow.keras.models import load_model
    except ImportError as exc:
        raise ImportError("TensorFlow is required to load the ASL model.") from exc

    model = load_model(model_path)
    with open(encoder_path, "rb") as file:
        label_encoder = pickle.load(file)
    with open(scaler_path, "rb") as file:
        scaler = pickle.load(file)

    print(f"Loaded model: {model_path}")
    print(f"Loaded label encoder: {encoder_path}")
    print(f"Loaded scaler: {scaler_path}")
    return model, label_encoder, scaler


def stabilization_buffer_decision(buffer: Iterable[str], threshold: int = 12):
    """Return the stable prediction if one class appears at least threshold times."""
    counts = Counter(item for item in buffer if item)
    if not counts:
        return None

    prediction, count = counts.most_common(1)[0]
    if count >= threshold:
        return prediction
    return None

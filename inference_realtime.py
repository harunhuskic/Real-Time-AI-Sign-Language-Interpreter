"""Run realtime ASL inference from a webcam feed."""

from __future__ import annotations

import argparse
import pickle
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pyttsx3

from utils import draw_landmark_info, load_models, normalize_landmarks, stabilization_buffer_decision


DEFAULT_CONFIDENCE_THRESHOLD = 0.85
MEDIUM_CONFIDENCE = 0.70
DEFAULT_BUFFER_SIZE = 15
DEFAULT_BUFFER_THRESHOLD = 12
DEFAULT_COOLDOWN_FRAMES = 20
DEFAULT_MARGIN_THRESHOLD = 0.08


@dataclass
class UiState:
    phrase: str
    status: str
    paused: bool
    cooldown: int
    vote_count: int
    vote_threshold: int
    last_registered: str | None
    confidence_threshold: float
    margin_threshold: float
    margin: float | None
    fps: float
    hand_detected: bool
    ai_mode: str
    uncertainty: float | None
    agreement: str | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run realtime ASL sign interpretation.")
    parser.add_argument("--model", default="asl_model.h5", help="Trained Keras model path.")
    parser.add_argument("--encoder", default="label_encoder.pkl", help="Saved LabelEncoder path.")
    parser.add_argument("--scaler", default="scaler.pkl", help="Saved StandardScaler path.")
    parser.add_argument("--rf-model", default="rf_model.pkl", help="Optional Random Forest ensemble model path.")
    parser.add_argument(
        "--ai-mode",
        choices=["auto", "neural", "ensemble"],
        default="auto",
        help="AI inference mode. auto uses ensemble when rf_model.pkl exists.",
    )
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index. Default: 0")
    parser.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD, help="Minimum confidence to accept a prediction.")
    parser.add_argument(
        "--margin",
        type=float,
        default=DEFAULT_MARGIN_THRESHOLD,
        help="Minimum gap between top-1 and top-2 predictions before registering a sign.",
    )
    parser.add_argument("--buffer-size", type=int, default=DEFAULT_BUFFER_SIZE, help="Prediction stabilization buffer size.")
    parser.add_argument("--buffer-threshold", type=int, default=DEFAULT_BUFFER_THRESHOLD, help="Votes needed to register a sign.")
    parser.add_argument("--cooldown", type=int, default=DEFAULT_COOLDOWN_FRAMES, help="Frames to wait after registering a sign.")
    parser.add_argument("--width", type=int, default=1280, help="Requested webcam width.")
    parser.add_argument("--height", type=int, default=720, help="Requested webcam height.")
    parser.add_argument("--no-mirror", action="store_true", help="Disable selfie-style horizontal mirroring.")
    parser.add_argument("--no-tts", action="store_true", help="Disable text-to-speech.")
    return parser.parse_args()


def speak_async(text: str) -> None:
    text = text.strip()
    if not text:
        return

    def worker() -> None:
        try:
            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()
        except Exception as exc:
            print(f"Text-to-speech failed: {exc}")

    threading.Thread(target=worker, daemon=True).start()


def apply_registered_prediction(prediction: str, phrase: str) -> str:
    if prediction == "SPACE":
        if phrase and not phrase.endswith(" "):
            return phrase + " "
        return phrase
    if prediction == "DELETE":
        return phrase[:-1]
    if prediction == "NOTHING":
        return phrase
    return phrase + prediction


def load_random_forest(path: str | Path, mode: str):
    path = Path(path)
    if mode == "neural":
        return None, "neural"
    if not path.exists():
        if mode == "ensemble":
            raise FileNotFoundError(f"Requested ensemble mode, but Random Forest model was not found: {path}")
        print(f"Random Forest ensemble not found at {path}; using neural mode.")
        return None, "neural"

    with path.open("rb") as file:
        model = pickle.load(file)
    print(f"Loaded Random Forest ensemble model: {path}")
    return model, "ensemble"


def prediction_color(confidence: float | None, threshold: float = DEFAULT_CONFIDENCE_THRESHOLD):
    if confidence is None:
        return (170, 170, 170)
    if confidence >= threshold:
        return (70, 230, 120)
    if confidence >= MEDIUM_CONFIDENCE:
        return (0, 220, 255)
    return (165, 165, 165)


def fit_text_to_width(text: str, max_width: int, font, font_scale: float, thickness: int) -> str:
    if cv2.getTextSize(text, font, font_scale, thickness)[0][0] <= max_width:
        return text

    suffix = "..."
    trimmed = text
    while trimmed:
        candidate = trimmed + suffix
        if cv2.getTextSize(candidate, font, font_scale, thickness)[0][0] <= max_width:
            return candidate
        trimmed = trimmed[1:]
    return suffix


def blend_rect(frame, x1: int, y1: int, x2: int, y2: int, color, alpha: float) -> None:
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def draw_progress_bar(frame, x: int, y: int, width: int, height: int, progress: float, color) -> None:
    progress = max(0.0, min(1.0, progress))
    cv2.rectangle(frame, (x, y), (x + width, y + height), (60, 60, 60), -1)
    cv2.rectangle(frame, (x, y), (x + int(width * progress), y + height), color, -1)
    cv2.rectangle(frame, (x, y), (x + width, y + height), (120, 120, 120), 1)


def draw_label(frame, text: str, origin: tuple[int, int], scale: float, color, thickness: int = 1) -> None:
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_top_predictions(frame, predictions: list[tuple[str, float]], x: int, y: int, width: int, threshold: float) -> None:
    draw_label(frame, "Top AI predictions", (x, y), 0.6, (230, 230, 230), 1)
    bar_y = y + 24
    for rank, (label, confidence) in enumerate(predictions[:3], start=1):
        row_y = bar_y + (rank - 1) * 35
        text = f"{rank}. {label}"
        draw_label(frame, text, (x, row_y + 18), 0.55, (235, 235, 235), 1)
        draw_progress_bar(frame, x + 95, row_y + 5, max(width - 170, 50), 14, confidence, prediction_color(confidence, threshold))
        draw_label(frame, f"{confidence:.0%}", (x + width - 62, row_y + 18), 0.5, (220, 220, 220), 1)


def draw_ui(frame, predictions: list[tuple[str, float]], ui: UiState):
    height, width = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    top_h = min(220, max(205, height // 3))
    bottom_h = min(130, max(104, height // 5))

    blend_rect(frame, 0, 0, width, top_h, (12, 14, 18), 0.82)
    blend_rect(frame, 0, height - bottom_h, width, height, (12, 14, 18), 0.84)

    prediction = predictions[0][0] if predictions else None
    confidence = predictions[0][1] if predictions else None
    color = prediction_color(confidence, ui.confidence_threshold)

    draw_label(frame, "AI ASL INTERPRETER", (24, 32), 0.72, (245, 245, 245), 2)
    draw_label(frame, f"FPS {ui.fps:.1f}", (max(width - 108, 24), 32), 0.55, (210, 210, 210), 1)

    if prediction and ui.hand_detected:
        label_scale = 2.5 if len(prediction) <= 5 else 1.65
        draw_label(frame, prediction, (24, 100), label_scale, color, 5)
        draw_label(frame, f"confidence {confidence:.1%}", (28, 138), 0.72, color, 2)
    else:
        draw_label(frame, "NO HAND", (24, 96), 1.8, (150, 150, 150), 4)
        draw_label(frame, "show one hand clearly inside the frame", (28, 136), 0.65, (170, 170, 170), 1)

    right_x = max(width // 2, 440)
    if right_x < width - 250:
        draw_top_predictions(frame, predictions, right_x, 58, width - right_x - 22, ui.confidence_threshold)
        uncertainty = "n/a" if ui.uncertainty is None else f"{ui.uncertainty:.2f}"
        agreement = ui.agreement or "single model"
        draw_label(frame, f"mode {ui.ai_mode.upper()} | uncertainty {uncertainty} | {agreement}", (right_x, top_h - 14), 0.45, (205, 205, 205), 1)

    status_color = (0, 220, 255) if ui.paused else (210, 210, 210)
    status = "PAUSED" if ui.paused else ui.status
    status = fit_text_to_width(status, max(width - 56, 80), font, 0.62, 1)
    draw_label(frame, status, (28, top_h - 14), 0.62, status_color, 1)

    vote_width = min(340, max(width - 56, 80))
    vote_progress = ui.vote_count / max(ui.vote_threshold, 1)
    draw_progress_bar(frame, 24, top_h - 48, vote_width, 12, vote_progress, (70, 230, 120))
    draw_label(frame, f"stable vote {ui.vote_count}/{ui.vote_threshold}", (28, top_h - 56), 0.46, (210, 210, 210), 1)

    if ui.cooldown > 0:
        draw_label(frame, f"cooldown {ui.cooldown}", (vote_width + 42, top_h - 38), 0.48, (0, 220, 255), 1)
    if ui.last_registered:
        draw_label(frame, f"last {ui.last_registered}", (vote_width + 42, top_h - 14), 0.48, (210, 210, 210), 1)
    if ui.margin is not None:
        draw_label(frame, f"margin {ui.margin:.0%}/{ui.margin_threshold:.0%}", (max(width - 190, 24), top_h - 38), 0.45, (200, 200, 200), 1)

    phrase_y = height - bottom_h + 46
    draw_label(frame, "Phrase", (24, phrase_y - 22), 0.58, (200, 200, 200), 1)
    visible_phrase = ui.phrase if ui.phrase else "_"
    visible_phrase = fit_text_to_width(visible_phrase, max(width - 48, 80), font, 1.0, 2)
    draw_label(frame, visible_phrase, (24, phrase_y + 16), 1.0, (255, 255, 255), 2)

    controls = "Q quit | Enter speak | Backspace delete | Space manual | C clear | P pause | +/- confidence | [] margin"
    controls = fit_text_to_width(controls, max(width - 48, 80), font, 0.52, 1)
    draw_label(frame, controls, (24, height - 24), 0.52, (190, 190, 190), 1)
    return frame


def normalized_entropy(probabilities: np.ndarray) -> float:
    clipped = np.clip(probabilities.astype(np.float64), 1e-9, 1.0)
    entropy = -float(np.sum(clipped * np.log(clipped)))
    return entropy / float(np.log(len(clipped)))


def predict_landmarks(model, label_encoder, scaler, landmark_array, top_k: int = 3, rf_model=None, ai_mode: str = "neural"):
    scaled = scaler.transform(np.asarray([landmark_array], dtype=np.float32))
    neural_probabilities = model.predict(scaled, verbose=0)[0]
    probabilities = neural_probabilities
    agreement = None

    if ai_mode == "ensemble" and rf_model is not None:
        rf_probabilities_raw = rf_model.predict_proba(scaled)[0]
        rf_probabilities = np.zeros_like(neural_probabilities, dtype=np.float64)
        for class_index, probability in zip(rf_model.classes_, rf_probabilities_raw):
            rf_probabilities[int(class_index)] = probability

        probabilities = (0.72 * neural_probabilities) + (0.28 * rf_probabilities)
        neural_top = int(np.argmax(neural_probabilities))
        rf_top = int(np.argmax(rf_probabilities))
        if neural_top == rf_top:
            agreement = "NN/RF agree"
        else:
            neural_label = label_encoder.inverse_transform([neural_top])[0]
            rf_label = label_encoder.inverse_transform([rf_top])[0]
            agreement = f"NN {neural_label} / RF {rf_label}"

    top_indices = np.argsort(probabilities)[-top_k:][::-1]
    labels = label_encoder.inverse_transform(top_indices)
    predictions = [(str(label), float(probabilities[index])) for label, index in zip(labels, top_indices)]
    metadata = {
        "uncertainty": normalized_entropy(probabilities),
        "agreement": agreement,
    }
    return predictions, metadata


def vote_count_for(buffer: deque[str], prediction: str | None) -> int:
    if not prediction:
        return 0
    return Counter(buffer).get(prediction, 0)


def update_confidence_threshold(current: float, delta: float) -> float:
    return max(0.50, min(0.99, round(current + delta, 2)))


def update_margin_threshold(current: float, delta: float) -> float:
    return max(0.00, min(0.40, round(current + delta, 2)))


def handle_key(key: int, phrase: str, paused: bool, confidence_threshold: float, margin_threshold: float, tts_enabled: bool):
    if key in (255, -1):
        return phrase, paused, confidence_threshold, margin_threshold, False

    if key in (ord("q"), ord("Q")):
        return phrase, paused, confidence_threshold, margin_threshold, True
    if key in (ord("p"), ord("P")):
        return phrase, not paused, confidence_threshold, margin_threshold, False
    if key in (ord("c"), ord("C")):
        return "", paused, confidence_threshold, margin_threshold, False
    if key in (8, 127):
        return phrase[:-1], paused, confidence_threshold, margin_threshold, False
    if key == 32:
        if phrase and not phrase.endswith(" "):
            return phrase + " ", paused, confidence_threshold, margin_threshold, False
        return phrase, paused, confidence_threshold, margin_threshold, False
    if key in (10, 13):
        if tts_enabled:
            speak_async(phrase)
        return phrase, paused, confidence_threshold, margin_threshold, False
    if key in (ord("+"), ord("=")):
        return phrase, paused, update_confidence_threshold(confidence_threshold, 0.02), margin_threshold, False
    if key in (ord("-"), ord("_")):
        return phrase, paused, update_confidence_threshold(confidence_threshold, -0.02), margin_threshold, False
    if key in (ord("]"), ord("}")):
        return phrase, paused, confidence_threshold, update_margin_threshold(margin_threshold, 0.02), False
    if key in (ord("["), ord("{")):
        return phrase, paused, confidence_threshold, update_margin_threshold(margin_threshold, -0.02), False

    return phrase, paused, confidence_threshold, margin_threshold, False


def main() -> None:
    args = parse_args()
    model, label_encoder, scaler = load_models(args.model, args.encoder, args.scaler)
    rf_model, active_ai_mode = load_random_forest(args.rf_model, args.ai_mode)
    print(f"AI gesture classes: {len(label_encoder.classes_)}")
    print(f"Active AI mode: {active_ai_mode}")
    print("Controls: Q quit, Enter speak, Backspace delete, Space manual space, C clear, P pause, +/- confidence, [] margin")

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not cap.isOpened():
        raise SystemExit(f"Unable to open webcam at index {args.camera}")

    confidence_threshold = max(0.50, min(0.99, args.confidence))
    margin_threshold = max(0.0, min(0.40, args.margin))
    buffer_threshold = max(1, args.buffer_threshold)
    prediction_buffer = deque(maxlen=max(buffer_threshold, args.buffer_size))
    cooldown = 0
    phrase = ""
    paused = False
    last_registered = None
    fps = 0.0
    last_frame_time = time.perf_counter()

    mp_hands = mp.solutions.hands
    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as hands:
        while True:
            success, frame = cap.read()
            if not success:
                print("Unable to read frame from webcam.")
                break

            if not args.no_mirror:
                frame = cv2.flip(frame, 1)

            now = time.perf_counter()
            elapsed = max(now - last_frame_time, 1e-6)
            last_frame_time = now
            fps = (fps * 0.85) + ((1.0 / elapsed) * 0.15) if fps else 1.0 / elapsed

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            predictions: list[tuple[str, float]] = []
            ai_metadata = {"uncertainty": None, "agreement": None}
            status = f"waiting for stable sign | threshold {confidence_threshold:.0%}"
            hand_detected = bool(results.multi_hand_landmarks)
            margin = None

            if hand_detected:
                hand_landmarks = results.multi_hand_landmarks[0]
                landmark_array = normalize_landmarks(hand_landmarks.landmark)
                predictions, ai_metadata = predict_landmarks(
                    model,
                    label_encoder,
                    scaler,
                    landmark_array,
                    top_k=3,
                    rf_model=rf_model,
                    ai_mode=active_ai_mode,
                )
                top_prediction, confidence = predictions[0]
                second_confidence = predictions[1][1] if len(predictions) > 1 else 0.0
                margin = confidence - second_confidence
                frame = draw_landmark_info(frame, hand_landmarks, top_prediction, confidence)

                if paused:
                    status = "paused | press P to resume"
                elif cooldown > 0:
                    if (
                        top_prediction != last_registered
                        and confidence >= confidence_threshold
                        and margin >= margin_threshold
                    ):
                        cooldown = 0
                        prediction_buffer.clear()
                        status = f"new sign detected: {top_prediction}"
                    else:
                        cooldown -= 1
                        status = "registered | release hand or change sign"
                elif confidence >= confidence_threshold and margin >= margin_threshold:
                    prediction_buffer.append(top_prediction)
                    stable_prediction = stabilization_buffer_decision(prediction_buffer, threshold=buffer_threshold)
                    status = f"analyzing {top_prediction} | threshold {confidence_threshold:.0%}"

                    if stable_prediction and stable_prediction == top_prediction:
                        phrase = apply_registered_prediction(stable_prediction, phrase)
                        last_registered = stable_prediction
                        prediction_buffer.clear()
                        cooldown = max(0, args.cooldown)
                        status = f"registered {stable_prediction}"
                else:
                    prediction_buffer.clear()
                    if confidence < confidence_threshold:
                        status = f"low confidence | raise hand or improve lighting ({confidence:.0%})"
                    else:
                        runner_up = predictions[1][0] if len(predictions) > 1 else "?"
                        status = f"ambiguous {top_prediction}/{runner_up} | hold clearer or lower margin with ["
            else:
                prediction_buffer.clear()
                cooldown = 0
                status = "no hand detected"

            current_prediction = predictions[0][0] if predictions else None
            ui = UiState(
                phrase=phrase,
                status=status,
                paused=paused,
                cooldown=cooldown,
                vote_count=vote_count_for(prediction_buffer, current_prediction),
                vote_threshold=buffer_threshold,
                last_registered=last_registered,
                confidence_threshold=confidence_threshold,
                margin_threshold=margin_threshold,
                margin=margin,
                fps=fps,
                hand_detected=hand_detected,
                ai_mode=active_ai_mode,
                uncertainty=ai_metadata["uncertainty"],
                agreement=ai_metadata["agreement"],
            )
            frame = draw_ui(frame, predictions, ui)
            cv2.imshow("Real-Time ASL AI Interpreter", frame)

            key = cv2.waitKey(1) & 0xFF
            phrase, paused, confidence_threshold, margin_threshold, should_quit = handle_key(
                key,
                phrase,
                paused,
                confidence_threshold,
                margin_threshold,
                tts_enabled=not args.no_tts,
            )
            if should_quit:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

"""Evaluate the trained ASL model on the reconstructed test split."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from utils import canonicalize_label, load_models


RANDOM_STATE = 42
FEATURE_COLUMNS = [f"{axis}{index}" for index in range(21) for axis in ("x", "y", "z")]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the trained ASL sign classifier.")
    parser.add_argument("--csv", default="landmarks.csv", help="Input landmark CSV. Default: landmarks.csv")
    parser.add_argument("--model", default="asl_model.h5", help="Trained Keras model path.")
    parser.add_argument("--encoder", default="label_encoder.pkl", help="Saved LabelEncoder path.")
    parser.add_argument("--scaler", default="scaler.pkl", help="Saved StandardScaler path.")
    parser.add_argument("--confusion-output", default="confusion_matrix.png", help="Confusion matrix image path.")
    return parser.parse_args()


def load_landmark_csv(csv_path: str | Path, label_encoder):
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Landmark CSV not found: {csv_path}")

    data = pd.read_csv(csv_path)
    if "label" not in data.columns:
        raise ValueError("CSV must contain a 'label' column.")

    missing = [column for column in FEATURE_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"CSV is missing {len(missing)} feature columns. First missing: {missing[0]}")

    labels = data["label"].astype(str).map(canonicalize_label).to_numpy()
    features = data[FEATURE_COLUMNS].astype("float32").to_numpy()
    known_classes = set(label_encoder.classes_)
    mask = np.asarray([label in known_classes for label in labels], dtype=bool)
    if not np.all(mask):
        dropped_counts = Counter(labels[~mask])
        print("Ignoring rows whose labels are not in the trained encoder:")
        for label, count in sorted(dropped_counts.items()):
            print(f"  {label}: {count}")
        labels = labels[mask]
        features = features[mask]

    encoded_labels = label_encoder.transform(labels)
    return features, encoded_labels


def reconstruct_test_split(features, encoded_labels):
    x_train, x_temp, y_train, y_temp = train_test_split(
        features,
        encoded_labels,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=encoded_labels,
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )
    return x_test, y_test


def save_confusion_matrix(matrix, class_names, output_path: str | Path) -> None:
    plt.figure(figsize=(20, 20))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        square=True,
        cbar=True,
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("ASL Sign Classification Confusion Matrix")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def print_top_confusions(matrix, class_names, limit: int = 5) -> None:
    confusion_only = matrix.copy()
    np.fill_diagonal(confusion_only, 0)

    pairs: list[tuple[int, str, str]] = []
    for true_index in range(confusion_only.shape[0]):
        for predicted_index in range(confusion_only.shape[1]):
            count = int(confusion_only[true_index, predicted_index])
            if count > 0:
                pairs.append((count, class_names[true_index], class_names[predicted_index]))

    pairs.sort(reverse=True, key=lambda item: item[0])

    print("\nTop confused letter pairs:")
    if not pairs:
        print("  No off-diagonal confusions found.")
        return

    for count, true_label, predicted_label in pairs[:limit]:
        print(f"  {true_label} confused with {predicted_label}: {count}")


def top_k_accuracy(y_true, probabilities, k: int) -> float:
    k = min(k, probabilities.shape[1])
    top_k_indices = np.argsort(probabilities, axis=1)[:, -k:]
    return float(np.mean([truth in predictions for truth, predictions in zip(y_true, top_k_indices)]))


def main() -> None:
    args = parse_args()
    model, label_encoder, scaler = load_models(args.model, args.encoder, args.scaler)
    class_names = list(label_encoder.classes_)

    features, encoded_labels = load_landmark_csv(args.csv, label_encoder)
    try:
        x_test, y_test = reconstruct_test_split(features, encoded_labels)
    except ValueError as exc:
        raise SystemExit(
            "Unable to reconstruct stratified test split. "
            "Make sure landmarks.csv matches the training data."
        ) from exc

    x_test_scaled = scaler.transform(x_test)
    probabilities = model.predict(x_test_scaled, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)

    print("\nClassification report")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=np.arange(len(class_names)),
            target_names=class_names,
            zero_division=0,
        )
    )

    matrix = confusion_matrix(y_test, y_pred, labels=np.arange(len(class_names)))
    save_confusion_matrix(matrix, class_names, args.confusion_output)
    print(f"Saved confusion matrix to {args.confusion_output}")

    print_top_confusions(matrix, class_names)

    overall_accuracy = accuracy_score(y_test, y_pred)
    print(f"\nOverall test accuracy: {overall_accuracy:.4f}")
    print(f"Top-1 accuracy: {top_k_accuracy(y_test, probabilities, 1):.4f}")
    print(f"Top-3 accuracy: {top_k_accuracy(y_test, probabilities, 3):.4f}")


if __name__ == "__main__":
    main()

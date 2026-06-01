"""Train the ASL landmark classifier and baseline comparison models."""

from __future__ import annotations

import argparse
import os
import pickle
import random
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

from utils import canonicalize_label


RANDOM_STATE = 42
FEATURE_COLUMNS = [f"{axis}{index}" for index in range(21) for axis in ("x", "y", "z")]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the ASL sign classifier.")
    parser.add_argument("--csv", default="landmarks.csv", help="Input landmark CSV. Default: landmarks.csv")
    parser.add_argument("--epochs", type=int, default=50, help="Maximum training epochs. Default: 50")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size. Default: 64")
    parser.add_argument("--model-output", default="asl_model.h5", help="Best Keras model output path.")
    parser.add_argument("--encoder-output", default="label_encoder.pkl", help="LabelEncoder output path.")
    parser.add_argument("--scaler-output", default="scaler.pkl", help="StandardScaler output path.")
    parser.add_argument("--curves-output", default="training_curves.png", help="Training curves image path.")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help="Random seed. Default: 42")
    parser.add_argument("--verbose", type=int, default=1, choices=[0, 1, 2], help="Keras training verbosity.")
    parser.add_argument(
        "--min-samples-per-class",
        type=int,
        default=7,
        help="Drop classes with fewer samples before stratified splitting. Default: 7",
    )
    return parser.parse_args()


def load_landmark_csv(csv_path: str | Path):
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
    return features, labels


def filter_rare_classes(features, labels, min_samples: int):
    counts = Counter(labels)
    kept_labels = {label for label, count in counts.items() if count >= min_samples}
    dropped = {label: count for label, count in sorted(counts.items()) if label not in kept_labels}

    if not kept_labels:
        raise ValueError(f"No classes have at least {min_samples} samples.")

    if dropped:
        print(f"Dropping classes with fewer than {min_samples} samples:")
        for label, count in dropped.items():
            print(f"  {label}: {count}")

    mask = np.asarray([label in kept_labels for label in labels], dtype=bool)
    return features[mask], labels[mask]


def split_dataset(features, labels):
    try:
        x_train, x_temp, y_train, y_temp = train_test_split(
            features,
            labels,
            test_size=0.30,
            random_state=RANDOM_STATE,
            stratify=labels,
        )
        x_val, x_test, y_val, y_test = train_test_split(
            x_temp,
            y_temp,
            test_size=0.50,
            random_state=RANDOM_STATE,
            stratify=y_temp,
        )
    except ValueError as exc:
        raise ValueError(
            "Unable to create stratified 70/15/15 split. "
            "Make sure every class has enough landmark rows."
        ) from exc

    return x_train, x_val, x_test, y_train, y_val, y_test


def build_model(num_classes: int) -> Sequential:
    model = Sequential(
        [
            Input(shape=(63,)),
            Dense(256, activation="relu"),
            BatchNormalization(),
            Dropout(0.4),
            Dense(128, activation="relu"),
            BatchNormalization(),
            Dropout(0.3),
            Dense(64, activation="relu"),
            Dropout(0.2),
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_pickle(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as file:
        pickle.dump(obj, file)


def plot_training_curves(history, output_path: str | Path) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history.history["accuracy"]) + 1)

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history.history["accuracy"], label="Train Accuracy")
    plt.plot(epochs, history.history["val_accuracy"], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history.history["loss"], label="Train Loss")
    plt.plot(epochs, history.history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def train_baselines(x_train, y_train, x_test, y_test) -> None:
    random_forest = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
    random_forest.fit(x_train, y_train)
    rf_predictions = random_forest.predict(x_test)
    rf_accuracy = accuracy_score(y_test, rf_predictions)
    print(f"Random Forest test accuracy: {rf_accuracy:.4f}")

    svm = LinearSVC(random_state=RANDOM_STATE, max_iter=5000, dual="auto")
    svm.fit(x_train, y_train)
    svm_predictions = svm.predict(x_test)
    svm_accuracy = accuracy_score(y_test, svm_predictions)
    print(f"SVM test accuracy: {svm_accuracy:.4f}")


def main() -> None:
    args = parse_args()
    os.environ.setdefault("PYTHONHASHSEED", str(args.seed))
    random.seed(args.seed)
    np.random.seed(args.seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(args.seed)
    except Exception:
        pass

    features, labels = load_landmark_csv(args.csv)
    features, labels = filter_rare_classes(features, labels, args.min_samples_per_class)
    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels)
    num_classes = len(label_encoder.classes_)

    print(f"Loaded {len(features):,} samples across {num_classes} classes.")
    print(f"Classes: {', '.join(label_encoder.classes_)}")

    try:
        x_train, x_val, x_test, y_train, y_val, y_test = split_dataset(features, encoded_labels)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_val_scaled = scaler.transform(x_val)
    x_test_scaled = scaler.transform(x_test)

    save_pickle(label_encoder, args.encoder_output)
    save_pickle(scaler, args.scaler_output)
    print(f"Saved label encoder to {args.encoder_output}")
    print(f"Saved scaler to {args.scaler_output}")

    y_train_categorical = to_categorical(y_train, num_classes=num_classes)
    y_val_categorical = to_categorical(y_val, num_classes=num_classes)

    model = build_model(num_classes)
    callbacks = [
        EarlyStopping(patience=10, restore_best_weights=True),
        ReduceLROnPlateau(patience=5, factor=0.5),
        ModelCheckpoint(args.model_output, save_best_only=True, monitor="val_accuracy", mode="max"),
    ]
    Path(args.model_output).parent.mkdir(parents=True, exist_ok=True)

    history = model.fit(
        x_train_scaled,
        y_train_categorical,
        validation_data=(x_val_scaled, y_val_categorical),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=args.verbose,
    )

    test_loss, test_accuracy = model.evaluate(
        x_test_scaled,
        to_categorical(y_test, num_classes=num_classes),
        verbose=0,
    )
    print(f"Final test accuracy: {test_accuracy:.4f}")
    print(f"Final test loss: {test_loss:.4f}")

    plot_training_curves(history, args.curves_output)
    print(f"Saved training curves to {args.curves_output}")
    print(f"Saved best Keras model to {args.model_output}")

    print("\nBaseline comparison")
    train_baselines(x_train_scaled, y_train, x_test_scaled, y_test)


if __name__ == "__main__":
    main()

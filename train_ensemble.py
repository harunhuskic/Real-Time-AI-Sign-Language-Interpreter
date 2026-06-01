"""Train an additional Random Forest AI model for realtime ensemble inference."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from utils import canonicalize_label


RANDOM_STATE = 42
FEATURE_COLUMNS = [f"{axis}{index}" for index in range(21) for axis in ("x", "y", "z")]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Random Forest ensemble model.")
    parser.add_argument("--csv", default="landmarks.csv", help="Input landmark CSV.")
    parser.add_argument("--encoder", default="label_encoder.pkl", help="Saved LabelEncoder path.")
    parser.add_argument("--scaler", default="scaler.pkl", help="Saved StandardScaler path.")
    parser.add_argument("--output", default="rf_model.pkl", help="Random Forest output path.")
    parser.add_argument("--trees", type=int, default=300, help="Number of Random Forest trees.")
    parser.add_argument("--test-size", type=float, default=0.15, help="Holdout size for reporting before final fit.")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help="Random seed.")
    return parser.parse_args()


def load_pickle(path: str | Path):
    with open(path, "rb") as file:
        return pickle.load(file)


def save_pickle(obj, path: str | Path) -> None:
    with open(path, "wb") as file:
        pickle.dump(obj, file)


def load_features(csv_path: str | Path, label_encoder, scaler):
    data = pd.read_csv(csv_path)
    labels = data["label"].astype(str).map(canonicalize_label).to_numpy()
    features = data[FEATURE_COLUMNS].astype("float32").to_numpy()

    known_classes = set(label_encoder.classes_)
    mask = np.asarray([label in known_classes for label in labels], dtype=bool)
    if not np.all(mask):
        dropped = pd.Series(labels[~mask]).value_counts().sort_index()
        print("Ignoring rows outside trained encoder classes:")
        for label, count in dropped.items():
            print(f"  {label}: {count}")
        labels = labels[mask]
        features = features[mask]

    encoded = label_encoder.transform(labels)
    scaled = scaler.transform(features)
    return scaled, encoded


def build_random_forest(trees: int, seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=trees,
        random_state=seed,
        n_jobs=-1,
        class_weight="balanced_subsample",
        max_features="sqrt",
    )


def main() -> None:
    args = parse_args()
    label_encoder = load_pickle(args.encoder)
    scaler = load_pickle(args.scaler)
    features, labels = load_features(args.csv, label_encoder, scaler)

    print(f"Loaded {len(features):,} samples across {len(label_encoder.classes_)} classes.")

    if args.test_size > 0:
        x_train, x_test, y_train, y_test = train_test_split(
            features,
            labels,
            test_size=args.test_size,
            random_state=args.seed,
            stratify=labels,
        )
        report_model = build_random_forest(args.trees, args.seed)
        report_model.fit(x_train, y_train)
        predictions = report_model.predict(x_test)
        accuracy = accuracy_score(y_test, predictions)
        print(f"Random Forest holdout accuracy: {accuracy:.4f}")
        print(
            classification_report(
                y_test,
                predictions,
                target_names=label_encoder.classes_,
                zero_division=0,
            )
        )

    final_model = build_random_forest(args.trees, args.seed)
    final_model.fit(features, labels)
    save_pickle(final_model, args.output)
    print(f"Saved ensemble Random Forest model to {args.output}")


if __name__ == "__main__":
    main()

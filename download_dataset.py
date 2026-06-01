"""Download the Kaggle ASL Alphabet dataset and print the training folder path."""

from __future__ import annotations

import argparse
from pathlib import Path

from utils import canonicalize_label


EXPECTED_CLASSES = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ") | {"DELETE", "NOTHING", "SPACE"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download the Kaggle ASL Alphabet dataset.")
    parser.add_argument(
        "--dataset",
        default="grassknoted/asl-alphabet",
        help="Kaggle dataset handle. Default: grassknoted/asl-alphabet",
    )
    return parser.parse_args()


def find_train_dir(root: Path) -> Path:
    candidates = []
    for path in [root, *root.rglob("*")]:
        if not path.is_dir():
            continue
        try:
            child_dirs = [child for child in path.iterdir() if child.is_dir()]
        except OSError:
            continue

        labels = {canonicalize_label(child.name) for child in child_dirs}
        score = len(labels & EXPECTED_CLASSES)
        if score:
            candidates.append((score, path))

    if not candidates:
        raise FileNotFoundError(f"Could not find ASL class folders inside {root}")

    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def summarize_dataset(train_dir: Path) -> None:
    total_images = 0
    rows = []
    for class_dir in sorted((path for path in train_dir.iterdir() if path.is_dir()), key=lambda path: canonicalize_label(path.name)):
        count = sum(1 for image in class_dir.iterdir() if image.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
        total_images += count
        rows.append((canonicalize_label(class_dir.name), count))

    print(f"Training directory: {train_dir}")
    print(f"Classes: {len(rows)}")
    print(f"Images: {total_images:,}")
    for label, count in rows:
        print(f"  {label}: {count:,}")


def main() -> None:
    args = parse_args()
    try:
        import kagglehub
    except ImportError as exc:
        raise SystemExit("kagglehub is required. Install requirements.txt first.") from exc

    dataset_path = Path(kagglehub.dataset_download(args.dataset))
    train_dir = find_train_dir(dataset_path)
    summarize_dataset(train_dir)


if __name__ == "__main__":
    main()

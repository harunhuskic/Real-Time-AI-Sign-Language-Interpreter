"""Create wrist-relative MediaPipe landmark features from ASL image folders."""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp_pool
import random
from collections import defaultdict
from pathlib import Path

import cv2
import mediapipe as mp

from utils import canonicalize_label, extract_landmarks


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_WORKER_HANDS = None


def _build_header() -> list[str]:
    header = ["label"]
    for index in range(21):
        header.extend([f"x{index}", f"y{index}", f"z{index}"])
    return header


def _iter_class_dirs(base_dir: Path):
    return sorted((path for path in base_dir.iterdir() if path.is_dir()), key=lambda path: canonicalize_label(path.name))


def _iter_image_files(class_dir: Path):
    return sorted(path for path in class_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract ASL hand landmarks into landmarks.csv.")
    parser.add_argument("base_dir", help="Path containing Kaggle ASL class folders such as A, B, SPACE, DELETE.")
    parser.add_argument("--output", default="landmarks.csv", help="CSV output path. Default: landmarks.csv")
    parser.add_argument(
        "--limit-per-class",
        type=int,
        default=None,
        help="Optional maximum number of images to process per class for quick tests.",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help="Optional class folder names to include, for example: --classes A B C space del nothing",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Shuffle images within each class before applying --limit-per-class.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed used with --shuffle. Default: 42")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel MediaPipe worker processes. Default: 1",
    )
    return parser.parse_args()


def _init_worker() -> None:
    global _WORKER_HANDS
    mp_hands = mp.solutions.hands
    _WORKER_HANDS = mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.3,
    )


def _process_image_task(task: tuple[str, Path]):
    label, image_path = task
    try:
        image = cv2.imread(str(image_path))
        if image is None:
            return label, None

        if _WORKER_HANDS is None:
            _init_worker()

        landmarks = extract_landmarks(image, _WORKER_HANDS)
        if landmarks is None:
            return label, None

        return label, landmarks.tolist()
    except Exception:
        return label, None


def main() -> None:
    args = parse_args()
    base_dir = Path(args.base_dir)
    output_path = Path(args.output)

    if not base_dir.exists() or not base_dir.is_dir():
        raise SystemExit(f"Dataset base directory does not exist or is not a directory: {base_dir}")

    selected_classes = None
    if args.classes:
        selected_classes = {canonicalize_label(label) for label in args.classes}

    tasks: list[tuple[str, Path]] = []
    for class_dir in _iter_class_dirs(base_dir):
        label = canonicalize_label(class_dir.name)
        if selected_classes is not None and label not in selected_classes:
            continue

        image_files = _iter_image_files(class_dir)
        if args.shuffle:
            rng = random.Random(args.seed + sum(ord(char) for char in label))
            rng.shuffle(image_files)
        if args.limit_per_class is not None:
            image_files = image_files[: args.limit_per_class]

        for image_path in image_files:
            tasks.append((label, image_path))

    if not tasks:
        raise SystemExit(f"No images found under {base_dir}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = None

    skipped_by_class: dict[str, int] = defaultdict(int)
    processed = 0
    saved = 0

    workers = max(1, int(args.workers))
    if workers > 1:
        print(f"Using {workers} MediaPipe worker processes.")

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(_build_header())

        if workers == 1:
            mp_hands = mp.solutions.hands
            with mp_hands.Hands(
                static_image_mode=True,
                max_num_hands=1,
                min_detection_confidence=0.3,
            ) as hands:
                iterator = tqdm(tasks, total=len(tasks), unit="img", desc="Extracting landmarks") if tqdm else tasks

                for label, image_path in iterator:
                    processed += 1
                    try:
                        image = cv2.imread(str(image_path))
                        if image is None:
                            skipped_by_class[label] += 1
                            continue

                        landmarks = extract_landmarks(image, hands)
                        if landmarks is None:
                            skipped_by_class[label] += 1
                            continue

                        writer.writerow([label, *landmarks.tolist()])
                        saved += 1
                    except Exception:
                        skipped_by_class[label] += 1
                        continue

                    if processed % 1000 == 0:
                        print(f"Processed {processed:,}/{len(tasks):,} images | Saved {saved:,}")
        else:
            context = mp_pool.get_context("spawn")
            chunksize = max(1, min(64, len(tasks) // (workers * 8) if workers else 1))
            with context.Pool(processes=workers, initializer=_init_worker) as pool:
                iterator = pool.imap_unordered(_process_image_task, tasks, chunksize=chunksize)
                if tqdm:
                    iterator = tqdm(iterator, total=len(tasks), unit="img", desc="Extracting landmarks")

                for label, landmarks in iterator:
                    processed += 1
                    if landmarks is None:
                        skipped_by_class[label] += 1
                    else:
                        writer.writerow([label, *landmarks])
                        saved += 1

                    if processed % 1000 == 0:
                        print(f"Processed {processed:,}/{len(tasks):,} images | Saved {saved:,}")

    print("\nDataset preparation complete")
    print(f"Total processed: {processed:,}")
    print(f"Total saved: {saved:,}")
    print("Total skipped per class:")
    labels = sorted({label for label, _ in tasks} | set(skipped_by_class))
    for label in labels:
        print(f"  {label}: {skipped_by_class.get(label, 0):,}")


if __name__ == "__main__":
    main()

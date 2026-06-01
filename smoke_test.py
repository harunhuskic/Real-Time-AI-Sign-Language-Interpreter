"""Run a quick synthetic end-to-end smoke test for the ASL project."""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


FEATURE_COLUMNS = [f"{axis}{index}" for index in range(21) for axis in ("x", "y", "z")]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a synthetic smoke test of the ASL pipeline.")
    parser.add_argument("--work-dir", default=None, help="Directory for temporary smoke-test artifacts.")
    parser.add_argument("--epochs", type=int, default=1, help="Training epochs for the smoke test.")
    parser.add_argument("--batch-size", type=int, default=16, help="Training batch size for the smoke test.")
    parser.add_argument("--skip-webcam", action="store_true", help="Skip the controlled one-frame webcam test.")
    parser.add_argument("--keep", action="store_true", help="Keep generated smoke-test artifacts.")
    return parser.parse_args()


def run_command(command: list[str], cwd: Path, env: dict[str, str] | None = None) -> None:
    printable = " ".join(f'"{part}"' if " " in part else part for part in command)
    print(f"\n$ {printable}", flush=True)
    completed = subprocess.run(command, cwd=cwd, env=env, text=True)
    if completed.returncode != 0:
        raise SystemExit(f"Command failed with exit code {completed.returncode}: {printable}")


def make_synthetic_csv(output_path: Path) -> None:
    import random

    random.seed(42)
    labels = ["A", "B", "C"]

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["label", *FEATURE_COLUMNS])

        for class_index, label in enumerate(labels):
            center = class_index * 3.0
            for _ in range(60):
                features = []
                for feature_index in range(63):
                    base = center + (feature_index % 3) * 0.1
                    features.append(round(base + random.uniform(-0.05, 0.05), 6))
                writer.writerow([label, *features])


def run_utility_checks(project_dir: Path) -> None:
    from collections import deque
    from types import SimpleNamespace

    sys.path.insert(0, str(project_dir))
    from utils import normalize_landmarks, stabilization_buffer_decision

    landmarks = [SimpleNamespace(x=float(i), y=float(i * 2), z=float(i * 3)) for i in range(21)]
    normalized = normalize_landmarks(landmarks)
    assert normalized.shape == (63,)
    assert normalized[:3].tolist() == [0.0, 0.0, 0.0]
    assert 0.02 < float(normalized[3]) < 0.04

    buffer = deque(["A"] * 12 + ["B"] * 3, maxlen=15)
    assert stabilization_buffer_decision(buffer, threshold=12) == "A"
    print("Utility checks passed.", flush=True)


def run_blank_dataset_check(project_dir: Path, work_dir: Path, python: str, env: dict[str, str]) -> None:
    import cv2
    import numpy as np

    dataset_dir = work_dir / "blank_dataset" / "A"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dataset_dir / "blank.jpg"), np.zeros((128, 128, 3), dtype=np.uint8))

    output_csv = work_dir / "blank_landmarks.csv"
    run_command([python, "prepare_dataset.py", str(dataset_dir.parent), "--output", str(output_csv)], project_dir, env)

    header = output_csv.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert len(header) == 64
    print("Blank dataset check passed.", flush=True)


def run_realtime_one_frame(project_dir: Path, work_dir: Path, python: str, env: dict[str, str]) -> None:
    script = f"""
import sys
from pathlib import Path
import cv2

project_dir = Path({str(project_dir)!r})
work_dir = Path({str(work_dir)!r})
sys.path.insert(0, str(project_dir))
sys.argv = [
    "inference_realtime.py",
    "--model", str(work_dir / "asl_model.h5"),
    "--encoder", str(work_dir / "label_encoder.pkl"),
    "--scaler", str(work_dir / "scaler.pkl"),
    "--ai-mode", "neural",
    "--camera", "0",
]
cv2.imshow = lambda *args, **kwargs: None
cv2.waitKey = lambda delay=1: ord("q")

import inference_realtime
inference_realtime.main()
print("Realtime one-frame check passed.")
"""
    run_command([python, "-c", script], project_dir, env)


def main() -> None:
    args = parse_args()
    project_dir = Path(__file__).resolve().parent
    python = sys.executable

    if args.work_dir:
        work_dir = Path(args.work_dir).resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
        cleanup = False
    else:
        work_dir = Path(tempfile.mkdtemp(prefix="asl_project_smoke_"))
        cleanup = not args.keep

    env = os.environ.copy()
    env.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    print(f"Project directory: {project_dir}", flush=True)
    print(f"Smoke-test directory: {work_dir}", flush=True)
    print(f"Python: {python}", flush=True)

    try:
        run_command(
            [
                python,
                "-m",
                "py_compile",
                "prepare_dataset.py",
                "train_model.py",
                "evaluate_model.py",
                "inference_realtime.py",
                "utils.py",
            ],
            project_dir,
            env,
        )
        run_utility_checks(project_dir)

        synthetic_csv = work_dir / "landmarks.csv"
        make_synthetic_csv(synthetic_csv)

        run_blank_dataset_check(project_dir, work_dir, python, env)

        run_command(
            [
                python,
                "train_model.py",
                "--csv",
                str(synthetic_csv),
                "--epochs",
                str(args.epochs),
                "--batch-size",
                str(args.batch_size),
                "--model-output",
                str(work_dir / "asl_model.h5"),
                "--encoder-output",
                str(work_dir / "label_encoder.pkl"),
                "--scaler-output",
                str(work_dir / "scaler.pkl"),
                "--curves-output",
                str(work_dir / "training_curves.png"),
            ],
            project_dir,
            env,
        )

        run_command(
            [
                python,
                "evaluate_model.py",
                "--csv",
                str(synthetic_csv),
                "--model",
                str(work_dir / "asl_model.h5"),
                "--encoder",
                str(work_dir / "label_encoder.pkl"),
                "--scaler",
                str(work_dir / "scaler.pkl"),
                "--confusion-output",
                str(work_dir / "confusion_matrix.png"),
            ],
            project_dir,
            env,
        )

        if args.skip_webcam:
            print("Skipping webcam check.", flush=True)
        else:
            run_realtime_one_frame(project_dir, work_dir, python, env)

        print("\nSmoke test completed successfully.", flush=True)
        print(f"Artifacts: {work_dir}", flush=True)
    finally:
        if cleanup:
            shutil.rmtree(work_dir, ignore_errors=True)
            print("Removed temporary smoke-test artifacts.", flush=True)


if __name__ == "__main__":
    main()

"""Convert an existing wrist-relative landmark CSV to scale-normalized features."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from utils import scale_normalize_points


FEATURE_COLUMNS = [f"{axis}{index}" for index in range(21) for axis in ("x", "y", "z")]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scale-normalize an existing landmark CSV.")
    parser.add_argument("--input", default="landmarks.csv", help="Input CSV path.")
    parser.add_argument("--output", default="landmarks_scaled.csv", help="Output CSV path.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing back to the same input path via a temporary file.",
    )
    return parser.parse_args()


def normalize_row(values):
    points = np.asarray(values, dtype=np.float32).reshape(21, 3)
    scaled = scale_normalize_points(points)
    return scaled.reshape(-1)


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)

    if input_path.resolve() == output_path.resolve() and not args.overwrite:
        raise SystemExit("Refusing to overwrite input without --overwrite.")

    data = pd.read_csv(input_path)
    missing = [column for column in ["label", *FEATURE_COLUMNS] if column not in data.columns]
    if missing:
        raise SystemExit(f"CSV is missing required columns. First missing column: {missing[0]}")

    features = data[FEATURE_COLUMNS].astype("float32").to_numpy()
    scaled = np.vstack([normalize_row(row) for row in features])
    data.loc[:, FEATURE_COLUMNS] = scaled

    target = output_path
    if input_path.resolve() == output_path.resolve():
        target = output_path.with_suffix(output_path.suffix + ".tmp")

    data.to_csv(target, index=False)
    if target != output_path:
        target.replace(output_path)

    print(f"Saved scale-normalized CSV to {output_path}")
    print(f"Rows: {len(data):,}")


if __name__ == "__main__":
    main()

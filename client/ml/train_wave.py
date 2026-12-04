"""Train a gesture classifier from labeled firmware Sensor CSV captures."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Sequence

from client.ml.dataset_logger import parse_sensor_line


CHANNELS = (
    "accel_x",
    "accel_y",
    "accel_z",
    "gyro_x",
    "gyro_y",
    "gyro_z",
    "roll",
    "pitch",
    "yaw",
    "mid",
    "ring",
    "thumb_bend",
    "thumb_splay",
)
STATISTICS = ("mean", "std", "min", "max", "range")
FEATURE_NAMES = tuple(
    f"{channel}_{statistic}"
    for channel in CHANNELS
    for statistic in STATISTICS
)
DEFAULT_ROOT = Path(__file__).resolve().parents[2]
CLASS_LABELS = ("wave", "thumbs_up", "thumbs_down", "handshake")


def load_windows(
    path: Path, label: str, window_size: int
) -> tuple[list[list[float]], list[str]]:
    """Load complete, non-overlapping windows from a firmware Sensor CSV."""
    samples: list[list[float]] = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                payload = parse_sensor_line(line)
            except (UnicodeDecodeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            if payload is None:
                continue
            samples.append(
                [
                    *payload["acceleration"],
                    *payload["gyroscope"],
                    *payload["orientation"],
                    *payload["flex"],
                ]
            )

    features = [
        _window_features(samples[start : start + window_size])
        for start in range(0, len(samples) - window_size + 1, window_size)
    ]
    if not features:
        raise ValueError(
            f"{path} has fewer than {window_size} valid Sensor samples"
        )
    return features, [label] * len(features)


def _window_features(window: Sequence[Sequence[float]]) -> list[float]:
    features = []
    for channel_index in range(len(CHANNELS)):
        values = [sample[channel_index] for sample in window]
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        minimum = min(values)
        maximum = max(values)
        features.extend(
            (mean, math.sqrt(variance), minimum, maximum, maximum - minimum)
        )
    return features


def train_model(
    dataset_paths: dict[str, Path],
    output_path: Path,
    window_size: int = 10,
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict[str, float | int]:
    """Evaluate and train a multi-class random forest."""
    if window_size < 2:
        raise ValueError("window size must be at least 2 samples")
    if not 0 < test_size < 1:
        raise ValueError("test size must be between 0 and 1")
    if tuple(dataset_paths) != CLASS_LABELS:
        raise ValueError(f"datasets must be provided in this order: {CLASS_LABELS}")

    features = []
    labels = []
    class_counts = {}
    for label, path in dataset_paths.items():
        class_features, class_labels = load_windows(path, label, window_size)
        features.extend(class_features)
        labels.extend(class_labels)
        class_counts[label] = len(class_features)
    if min(class_counts.values()) < 2:
        raise ValueError("each class needs at least two complete windows")

    try:
        from joblib import dump
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score, classification_report
        from sklearn.model_selection import train_test_split
    except ImportError as error:
        raise RuntimeError(
            "training dependencies are missing; install with "
            "python -m pip install -r requirements-ml.txt"
        ) from error

    train_features, test_features, train_labels, test_labels = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )
    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(train_features, train_labels)
    predictions = model.predict(test_features)
    accuracy = float(accuracy_score(test_labels, predictions))
    print(
        "Windows: "
        + ", ".join(f"{label}={count}" for label, count in class_counts.items())
    )
    print(f"Holdout accuracy: {accuracy:.3f}")
    print(
        classification_report(
            test_labels,
            predictions,
            labels=CLASS_LABELS,
            zero_division=0,
        )
    )

    model.fit(features, labels)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dump(
        {
            "model": model,
            "classes": CLASS_LABELS,
            "channels": CHANNELS,
            "statistics": STATISTICS,
            "window_size": window_size,
            "feature_names": FEATURE_NAMES,
            "holdout_accuracy": accuracy,
            "class_counts": class_counts,
        },
        output_path,
    )
    print(f"Saved model: {output_path}")
    return {"accuracy": accuracy, **class_counts}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a four-class gesture classifier from Sensor CSV captures."
    )
    parser.add_argument(
        "--wave", type=Path, default=DEFAULT_ROOT / "wave", help="wave capture file"
    )
    parser.add_argument(
        "--up",
        type=Path,
        default=DEFAULT_ROOT / "up",
        help="thumbs-up capture file",
    )
    parser.add_argument(
        "--down",
        type=Path,
        default=DEFAULT_ROOT / "down",
        help="thumbs-down capture file",
    )
    parser.add_argument(
        "--handshake",
        type=Path,
        default=DEFAULT_ROOT / "handshake",
        help="handshake capture file",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_ROOT / "client/ml/models/gesture_classifier.joblib",
        help="output model bundle path",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=10,
        help="samples per feature window (default: %(default)s)",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.25,
        help="holdout fraction (default: %(default)s)",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="split and model random seed (default: %(default)s)",
    )
    args = parser.parse_args()
    try:
        train_model(
            {
                "wave": args.wave,
                "thumbs_up": args.up,
                "thumbs_down": args.down,
                "handshake": args.handshake,
            },
            args.output,
            window_size=args.window_size,
            test_size=args.test_size,
            random_state=args.random_state,
        )
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Training failed: {error}\n")


if __name__ == "__main__":
    main()
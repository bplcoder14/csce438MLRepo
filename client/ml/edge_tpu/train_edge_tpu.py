"""Train and compile the four-class gesture model for Coral Edge TPU."""

import argparse
import json
import subprocess
from pathlib import Path

from client.ml.train_wave import (
    CHANNELS,
    CLASS_LABELS,
    FEATURE_NAMES,
    STATISTICS,
    load_windows,
)


ROOT = Path(__file__).resolve().parents[3]


def _stratified_split(labels, test_size, random_state, np):
    random = np.random.default_rng(random_state)
    train_indices = []
    test_indices = []
    for class_index in range(len(CLASS_LABELS)):
        class_indices = np.flatnonzero(labels == class_index)
        if len(class_indices) < 2:
            raise ValueError(
                f"class {CLASS_LABELS[class_index]} needs at least two windows"
            )
        random.shuffle(class_indices)
        test_count = min(
            len(class_indices) - 1,
            max(1, round(len(class_indices) * test_size)),
        )
        test_indices.extend(class_indices[:test_count])
        train_indices.extend(class_indices[test_count:])
    random.shuffle(train_indices)
    random.shuffle(test_indices)
    return np.asarray(train_indices), np.asarray(test_indices)


def _build_model(tf, feature_count, class_count):
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(feature_count,), name="gesture_features"),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(class_count, name="gesture_logits"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    return model


def train_and_compile(
    dataset_paths,
    output_path,
    window_size=10,
    test_size=0.25,
    random_state=42,
):
    """Train, evaluate, quantize, and Edge TPU-compile a gesture model."""
    if window_size < 2:
        raise ValueError("window size must be at least 2 samples")
    if not 0 < test_size < 1:
        raise ValueError("test size must be between 0 and 1")
    if tuple(dataset_paths) != CLASS_LABELS:
        raise ValueError(f"datasets must be provided in this order: {CLASS_LABELS}")

    try:
        import numpy as np
        import tensorflow as tf
    except ImportError as error:
        raise RuntimeError(
            "TensorFlow dependencies are missing; build the Coral image first"
        ) from error

    np.random.seed(random_state)
    tf.random.set_seed(random_state)
    feature_rows = []
    label_rows = []
    class_counts = {}
    for class_index, (label, path) in enumerate(dataset_paths.items()):
        windows, _ = load_windows(path, label, window_size)
        feature_rows.extend(windows)
        label_rows.extend([class_index] * len(windows))
        class_counts[label] = len(windows)

    features = np.asarray(feature_rows, dtype=np.float32)
    labels = np.asarray(label_rows, dtype=np.int64)
    train_indices, test_indices = _stratified_split(
        labels, test_size, random_state, np
    )
    train_mean = features[train_indices].mean(axis=0)
    train_scale = features[train_indices].std(axis=0)
    train_scale[train_scale == 0] = 1.0
    normalized = (features - train_mean) / train_scale

    evaluation_model = _build_model(tf, len(FEATURE_NAMES), len(CLASS_LABELS))
    history = evaluation_model.fit(
        normalized[train_indices],
        labels[train_indices],
        validation_data=(normalized[test_indices], labels[test_indices]),
        epochs=150,
        batch_size=8,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=12, restore_best_weights=True
            )
        ],
        verbose=0,
    )
    _, accuracy = evaluation_model.evaluate(
        normalized[test_indices], labels[test_indices], verbose=0
    )
    predicted = np.argmax(
        evaluation_model.predict(normalized[test_indices], verbose=0), axis=1
    )
    confusion = tf.math.confusion_matrix(
        labels[test_indices], predicted, num_classes=len(CLASS_LABELS)
    ).numpy()
    print(
        "Windows: "
        + ", ".join(f"{label}={count}" for label, count in class_counts.items())
    )
    print(f"Holdout accuracy: {float(accuracy):.3f}")
    print("Holdout confusion matrix (rows=true, columns=predicted):")
    print(confusion)

    full_mean = features.mean(axis=0)
    full_scale = features.std(axis=0)
    full_scale[full_scale == 0] = 1.0
    full_normalized = (features - full_mean) / full_scale
    final_model = _build_model(tf, len(FEATURE_NAMES), len(CLASS_LABELS))
    final_model.fit(
        full_normalized,
        labels,
        epochs=max(1, len(history.epoch)),
        batch_size=8,
        verbose=0,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    converter = tf.lite.TFLiteConverter.from_keras_model(final_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    def representative_dataset():
        for row in full_normalized:
            yield [row.reshape(1, -1).astype(np.float32)]

    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8
    ]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    output_path.write_bytes(converter.convert())

    metadata = {
        "classes": CLASS_LABELS,
        "channels": CHANNELS,
        "statistics": STATISTICS,
        "window_size": window_size,
        "feature_names": FEATURE_NAMES,
        "normalization_mean": full_mean.tolist(),
        "normalization_scale": full_scale.tolist(),
        "input_type": "int8",
        "output_type": "int8 logits; apply softmax after dequantization",
        "holdout_accuracy": float(accuracy),
        "class_counts": class_counts,
    }
    metadata_path = output_path.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

    try:
        subprocess.run(
            [
                "edgetpu_compiler",
                "-o",
                str(output_path.parent),
                str(output_path),
            ],
            check=True,
        )
    except FileNotFoundError as error:
        raise RuntimeError("edgetpu_compiler was not found in PATH") from error

    compiled_path = output_path.with_name(
        f"{output_path.stem}_edgetpu{output_path.suffix}"
    )
    if not compiled_path.exists():
        raise RuntimeError(f"compiler did not create {compiled_path}")
    print(f"Saved quantized model: {output_path}")
    print(f"Saved Edge TPU model: {compiled_path}")
    print(f"Saved preprocessing metadata: {metadata_path}")
    return float(accuracy)


def main():
    parser = argparse.ArgumentParser(
        description="Train and compile the four-class gesture model for Coral."
    )
    parser.add_argument("--wave", type=Path, default=ROOT / "wave")
    parser.add_argument("--up", type=Path, default=ROOT / "up")
    parser.add_argument("--down", type=Path, default=ROOT / "down")
    parser.add_argument("--handshake", type=Path, default=ROOT / "handshake")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "client/ml/models/gesture_classifier_int8.tflite",
    )
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    try:
        train_and_compile(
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
        parser.exit(1, f"Edge TPU training failed: {error}\n")


if __name__ == "__main__":
    main()
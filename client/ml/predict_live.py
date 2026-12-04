"""Poll glove telemetry and report gestures from the trained model."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from client.ml.dataset_logger import parse_sensor_response
from client.ml.train_wave import _window_features


DEFAULT_ROOT = Path(__file__).resolve().parents[2]


class LiveGesturePredictor:
    """Convert telemetry responses into non-overlapping model predictions."""

    def __init__(self, bundle: dict[str, Any], confidence_threshold: float) -> None:
        if not 0 <= confidence_threshold <= 1:
            raise ValueError("confidence threshold must be between 0 and 1")
        self.model = bundle["model"]
        self.window_size = int(bundle["window_size"])
        self.classes = tuple(str(label) for label in self.model.classes_)
        if self.window_size < 2:
            raise ValueError("model window size must be at least 2 samples")
        if set(self.classes) != set(bundle["classes"]):
            raise ValueError("model classes do not match the saved bundle metadata")
        if not hasattr(self.model, "predict_proba"):
            raise ValueError("model must support predict_proba for confidence output")

        self.confidence_threshold = confidence_threshold
        self.samples: list[list[float]] = []
        self.last_timestamp: int | None = None

    def process_response(
        self, body: str | bytes
    ) -> list[tuple[int, str | None, float]]:
        """Return predictions for complete windows in one HTTP response."""
        if isinstance(body, bytes):
            body = body.decode("utf-8", errors="strict")
        if not body.strip():
            return []

        detections = []
        for payload in parse_sensor_response(body):
            timestamp = int(payload["timestamp"])
            if self.last_timestamp is not None and timestamp <= self.last_timestamp:
                continue
            self.last_timestamp = timestamp
            self.samples.append(
                [
                    *payload["acceleration"],
                    *payload["gyroscope"],
                    *payload["orientation"],
                    *payload["flex"],
                ]
            )
            if len(self.samples) < self.window_size:
                continue

            features = _window_features(self.samples)
            probabilities = self.model.predict_proba([features])[0]
            class_index = int(probabilities.argmax())
            confidence = float(probabilities[class_index])
            gesture = (
                self.classes[class_index]
                if confidence >= self.confidence_threshold
                else None
            )
            detections.append((timestamp, gesture, confidence))
            self.samples.clear()

        return detections


def load_model_bundle(model_path: Path) -> dict[str, Any]:
    """Load the local scikit-learn model bundle."""
    try:
        from joblib import load
    except ImportError as error:
        raise RuntimeError(
            "joblib is missing; install with "
            "python -m pip install -r requirements-ml.txt"
        ) from error

    bundle = load(model_path)
    required_keys = {"model", "classes", "window_size"}
    missing_keys = required_keys.difference(bundle)
    if missing_keys:
        raise ValueError(
            f"model bundle is missing metadata: {', '.join(sorted(missing_keys))}"
        )
    return bundle


def poll_telemetry(
    endpoint: str,
    predictor: LiveGesturePredictor,
    interval: float,
    timeout: float,
) -> None:
    """Poll the HTTP endpoint continuously and print completed predictions."""
    if not endpoint.startswith(("http://", "https://")):
        raise ValueError("URL must start with http:// or https://")
    if interval <= 0:
        raise ValueError("polling interval must be greater than zero")
    if timeout <= 0:
        raise ValueError("request timeout must be greater than zero")

    print(f"Reading glove telemetry from {endpoint}", flush=True)
    print(
        f"Model classes: {', '.join(predictor.classes)}; "
        f"window: {predictor.window_size} samples; "
        f"minimum confidence: {predictor.confidence_threshold:.2f}",
        flush=True,
    )
    while True:
        try:
            with urlopen(endpoint, timeout=timeout) as response:
                body = response.read()
            for timestamp, gesture, confidence in predictor.process_response(body):
                result = gesture if gesture is not None else "No Gesture"
                print(
                    f"timestamp_ms={timestamp} gesture={result} "
                    f"confidence={confidence:.3f}",
                    flush=True,
                )
        except (HTTPError, URLError, TimeoutError, OSError, UnicodeDecodeError, ValueError) as error:
            print(f"Telemetry read failed: {error}", file=sys.stderr, flush=True)
        time.sleep(interval)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Classify gestures from the glove's HTTP Sensor CSV endpoint."
    )
    parser.add_argument(
        "--url",
        required=True,
        help="HTTP or HTTPS URL returning firmware Sensor CSV records",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_ROOT / "client/ml/models/gesture_classifier.joblib",
        help="trained model bundle (default: %(default)s)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.1,
        help="delay between HTTP polls in seconds (default: %(default)s)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="HTTP request timeout in seconds (default: %(default)s)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.6,
        help="minimum probability to report a gesture (default: %(default)s)",
    )
    args = parser.parse_args()

    try:
        bundle = load_model_bundle(args.model)
        predictor = LiveGesturePredictor(bundle, args.confidence)
        poll_telemetry(args.url, predictor, args.interval, args.timeout)
    except KeyboardInterrupt:
        print("Stopped gesture detection.")
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Gesture detection failed: {error}\n")


if __name__ == "__main__":
    main()